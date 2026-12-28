#nullable enable
namespace T4Engine.Inference;

/// <summary>Sampling parameters shared by ordinary sampling and sampled MTP.</summary>
public sealed record SamplingOptions(
    float Temperature,
    float TopP,
    int TopK,
    float MinP,
    float RepeatPenalty,
    int[] RecentTokens);

public readonly record struct LogitCandidate(int Id, float Logit);

/// <summary>Result of one sampled speculative step.</summary>
public sealed record SpeculativeStepResult(
    int[] Tokens,
    int DraftCount,
    int AcceptedCount,
    bool Rejected);

/// <summary>
/// Sparse probability distribution over token ids. Candidate construction mirrors
/// OpenAiServer.SampleNext: repeat penalty, temperature, 20-nat candidate cutoff,
/// top-k, min-p, top-p, then renormalization over kept candidates.
/// </summary>
public sealed class SamplingDistribution
{
    readonly Dictionary<int, double> _probs;
    readonly (int Id, double Prob)[] _ordered;

    SamplingDistribution(Dictionary<int, double> probs)
    {
        _probs = probs;
        _ordered = probs
            .Select(kv => (Id: kv.Key, Prob: kv.Value))
            .OrderByDescending(x => x.Prob)
            .ThenBy(x => x.Id)
            .ToArray();
    }

    public IReadOnlyDictionary<int, double> Probabilities => _probs;
    public double ProbabilityOf(int tokenId) => _probs.TryGetValue(tokenId, out double p) ? p : 0.0;
    public int ArgMax => _ordered.Length == 0 ? -1 : _ordered[0].Id;

    public int Sample(Random rng)
    {
        if (_ordered.Length == 0) throw new InvalidOperationException("Cannot sample an empty distribution.");
        double r = rng.NextDouble();
        double acc = 0.0;
        foreach (var (id, prob) in _ordered)
        {
            acc += prob;
            if (r < acc) return id;
        }
        return _ordered[^1].Id;
    }

    public static SamplingDistribution FromLogits(
        ReadOnlySpan<float> logits,
        SamplingOptions options,
        IReadOnlyList<int>? recentTokensOverride = null,
        bool applyRepeatPenalty = true)
    {
        if (logits.Length == 0) throw new ArgumentException("Logits must not be empty.", nameof(logits));
        float temperature = options.Temperature;
        HashSet<int>? penalized = PenalizedTokens(options, recentTokensOverride, applyRepeatPenalty, logits.Length);
        if (temperature <= 0f || options.TopK == 1)
        {
            int best = 0;
            float bestVal = AdjustedLogit(logits, 0, options, penalized);
            for (int i = 1; i < logits.Length; i++)
            {
                float v = AdjustedLogit(logits, i, options, penalized);
                if (v > bestVal)
                {
                    bestVal = v;
                    best = i;
                }
            }
            return new SamplingDistribution(new Dictionary<int, double> { [best] = 1.0 });
        }

        float invT = 1.0f / temperature;
        var scaled = new float[logits.Length];
        float maxLogit = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            float v = AdjustedLogit(logits, i, options, penalized) * invT;
            scaled[i] = v;
            if (v > maxLogit) maxLogit = v;
        }

        var cands = new List<(double Weight, int Id)>(256);
        double sumExp = 0.0;
        float cutoff = maxLogit - 20.0f;
        for (int i = 0; i < scaled.Length; i++)
        {
            float v = scaled[i];
            if (v > cutoff)
            {
                double w = Math.Exp(v - maxLogit);
                cands.Add((w, i));
                sumExp += w;
            }
        }
        if (cands.Count == 0)
        {
            int best = 0;
            for (int i = 1; i < scaled.Length; i++) if (scaled[i] > scaled[best]) best = i;
            return new SamplingDistribution(new Dictionary<int, double> { [best] = 1.0 });
        }

        cands.Sort((a, b) => b.Weight.CompareTo(a.Weight));
        int limit = cands.Count;
        if (options.TopK > 0 && options.TopK < limit) limit = options.TopK;
        if (options.MinP > 0f)
        {
            double minThresh = cands[0].Weight * options.MinP;
            int k = 1;
            while (k < limit && cands[k].Weight >= minThresh) k++;
            limit = k;
        }

        double cum = 0.0;
        int keep = 0;
        for (int i = 0; i < limit; i++)
        {
            cum += cands[i].Weight / sumExp;
            keep = i + 1;
            if (options.TopP < 1.0f && cum >= options.TopP) break;
        }

        double keptSum = 0.0;
        for (int i = 0; i < keep; i++) keptSum += cands[i].Weight;
        var probs = new Dictionary<int, double>(keep);
        for (int i = 0; i < keep; i++)
            probs[cands[i].Id] = cands[i].Weight / keptSum;
        return new SamplingDistribution(probs);
    }

    /// <summary>
    /// Phase-2 sparse construction from GPU-extracted candidates.
    /// totalSumExp is the full-vocab sum of exp(scaledLogit-maxScaledLogit)
    /// over the same 20-nat cutoff as FromLogits, so candidate coverage is
    /// measured against true total mass. Returns false (caller falls back to
    /// full logits) when coverage is below 99.9% or below top_p.
    /// Repeat penalty is not handled here; callers fall back when it != 1.
    /// </summary>
    public static bool TryFromCandidates(
        IReadOnlyList<LogitCandidate> candidates,
        float maxScaledLogit,
        double totalSumExp,
        SamplingOptions options,
        int keepLimit,
        out SamplingDistribution? distribution,
        out double coverage)
    {
        distribution = null;
        coverage = 0;
        if (candidates.Count == 0 || totalSumExp <= 0 || options.Temperature <= 0f || options.TopK == 1)
            return false;
        float invT = 1.0f / options.Temperature;
        var seen = new HashSet<int>();
        var cands = new List<(double Weight, int Id)>(candidates.Count);
        foreach (var c in candidates)
        {
            if (c.Id < 0 || !seen.Add(c.Id)) continue;
            double w = Math.Exp(c.Logit * invT - maxScaledLogit);
            if (w > 0) cands.Add((w, c.Id));
        }
        if (cands.Count == 0) return false;
        cands.Sort((a, b) => b.Weight.CompareTo(a.Weight));
        if (keepLimit > 0 && cands.Count > keepLimit) cands.RemoveRange(keepLimit, cands.Count - keepLimit);
        double candSum = 0;
        foreach (var c in cands) candSum += c.Weight;
        coverage = candSum / totalSumExp;
        double required = Math.Max(0.999, options.TopP < 1.0f ? options.TopP : 0.999);
        if (coverage < required) return false;

        int limit = cands.Count;
        if (options.TopK > 0 && options.TopK < limit) limit = options.TopK;
        if (options.MinP > 0f)
        {
            double minThresh = cands[0].Weight * options.MinP;
            int k = 1;
            while (k < limit && cands[k].Weight >= minThresh) k++;
            limit = k;
        }
        double cum = 0;
        int keep = 0;
        for (int i = 0; i < limit; i++)
        {
            cum += cands[i].Weight / totalSumExp;
            keep = i + 1;
            if (options.TopP < 1.0f && cum >= options.TopP) break;
        }
        if (options.TopP < 1.0f && cum < options.TopP) return false;
        double keptSum = 0;
        for (int i = 0; i < keep; i++) keptSum += cands[i].Weight;
        var probs = new Dictionary<int, double>(keep);
        for (int i = 0; i < keep; i++) probs[cands[i].Id] = cands[i].Weight / keptSum;
        distribution = new SamplingDistribution(probs);
        return true;
    }

    public static int SampledTopKLimit()
    {
        string? v = Environment.GetEnvironmentVariable("T4_MTP_SAMPLED_TOPK");
        if (string.IsNullOrWhiteSpace(v)) return 2048;
        return int.TryParse(v, out int n) ? Math.Clamp(n, 0, 8192) : 2048;
    }

    static HashSet<int>? PenalizedTokens(
        SamplingOptions options,
        IReadOnlyList<int>? recentTokensOverride,
        bool applyRepeatPenalty,
        int vocab)
    {
        if (!applyRepeatPenalty || options.RepeatPenalty == 1.0f) return null;
        IReadOnlyList<int> recent = recentTokensOverride ?? options.RecentTokens;
        int start = Math.Max(0, recent.Count - 64);
        var seen = new HashSet<int>(64);
        for (int i = start; i < recent.Count; i++)
        {
            int tid = recent[i];
            if ((uint)tid < (uint)vocab) seen.Add(tid);
        }
        return seen;
    }

    static float AdjustedLogit(
        ReadOnlySpan<float> logits,
        int tokenId,
        SamplingOptions options,
        HashSet<int>? penalized)
    {
        float v = logits[tokenId];
        if (penalized == null || !penalized.Contains(tokenId)) return v;
        return v > 0 ? v / options.RepeatPenalty : v * options.RepeatPenalty;
    }

    /// <summary>Residual distribution norm(max(0, target - draft)).</summary>
    public static SamplingDistribution Residual(SamplingDistribution target, SamplingDistribution draft)
    {
        var probs = new Dictionary<int, double>();
        double sum = 0.0;
        foreach (var (id, p) in target._probs)
        {
            double r = p - draft.ProbabilityOf(id);
            if (r > 0)
            {
                probs[id] = r;
                sum += r;
            }
        }
        if (sum <= 0)
        {
            // Numerical guard: distributions are effectively identical.
            return target;
        }
        foreach (int id in probs.Keys.ToArray())
            probs[id] /= sum;
        return new SamplingDistribution(probs);
    }

    public static bool AcceptDraft(double targetProb, double draftProb, Random rng)
    {
        if (draftProb <= 0) return false;
        double acceptProb = Math.Min(1.0, targetProb / draftProb);
        return rng.NextDouble() < acceptProb;
    }
}
