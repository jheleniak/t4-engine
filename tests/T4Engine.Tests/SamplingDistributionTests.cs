using T4Engine.Inference;
using Xunit;

namespace T4Engine.Tests;

public sealed class SamplingDistributionTests
{
    static SamplingOptions Options(
        float temperature = 1.0f,
        float topP = 1.0f,
        int topK = 0,
        float minP = 0.0f,
        float repeatPenalty = 1.0f,
        int[]? recent = null) =>
        new(temperature, topP, topK, minP, repeatPenalty, recent ?? Array.Empty<int>());

    [Fact]
    public void TemperatureDistributionSumsToOne()
    {
        var dist = SamplingDistribution.FromLogits(new float[] { 2, 1, 0, -1 }, Options());
        Assert.Equal(1.0, dist.Probabilities.Values.Sum(), precision: 10);
        Assert.True(dist.ProbabilityOf(0) > dist.ProbabilityOf(1));
    }

    [Fact]
    public void TopKOneIsDeterministic()
    {
        var dist = SamplingDistribution.FromLogits(
            new float[] { 0, 3, 1 }, Options(temperature: 1.0f, topK: 1));
        Assert.Equal(1.0, dist.ProbabilityOf(1));
        Assert.Equal(1, dist.Sample(new Random(123)));
    }

    [Fact]
    public void RepeatPenaltyLowersRecentTokenProbability()
    {
        float[] logits = { 2, 1, 0 };
        var plain = SamplingDistribution.FromLogits(logits, Options());
        var penalized = SamplingDistribution.FromLogits(
            logits, Options(repeatPenalty: 2.0f, recent: new[] { 0 }));
        Assert.True(penalized.ProbabilityOf(0) < plain.ProbabilityOf(0));
    }

    [Fact]
    public void ResidualMatchesNormalizedPositiveDifference()
    {
        var target = SamplingDistribution.FromLogits(new float[] { 2, 0, 0 }, Options());
        var draft = SamplingDistribution.FromLogits(new float[] { 0, 2, 0 }, Options());
        var residual = SamplingDistribution.Residual(target, draft);

        double expected0 = Math.Max(0, target.ProbabilityOf(0) - draft.ProbabilityOf(0));
        double expected1 = Math.Max(0, target.ProbabilityOf(1) - draft.ProbabilityOf(1));
        double expected2 = Math.Max(0, target.ProbabilityOf(2) - draft.ProbabilityOf(2));
        double sum = expected0 + expected1 + expected2;

        Assert.Equal(expected0 / sum, residual.ProbabilityOf(0), precision: 10);
        Assert.Equal(expected1 / sum, residual.ProbabilityOf(1), precision: 10);
        Assert.Equal(expected2 / sum, residual.ProbabilityOf(2), precision: 10);
        Assert.Equal(1.0, residual.Probabilities.Values.Sum(), precision: 10);
    }

    [Fact]
    public void CandidateDistributionMatchesFullLogitsWhenCoverageHigh()
    {
        float[] logits = { 3, 2, 1, 0, -1 };
        double total = logits.Sum(v => Math.Exp(v - 3));
        var cands = logits.Select((v, i) => new LogitCandidate(i, v)).ToList();
        bool ok = SamplingDistribution.TryFromCandidates(cands, 3, total, Options(topP: 0.95f), 2048, out var sparse, out double coverage);
        var full = SamplingDistribution.FromLogits(logits, Options(topP: 0.95f));
        Assert.True(ok);
        Assert.Equal(1.0, coverage, precision: 10);
        foreach (int id in full.Probabilities.Keys)
            Assert.Equal(full.ProbabilityOf(id), sparse!.ProbabilityOf(id), precision: 10);
    }

    [Fact]
    public void CandidateDistributionFallsBackWhenCoverageLow()
    {
        var cands = new List<LogitCandidate> { new(0, 0), new(1, -0.1f) };
        bool ok = SamplingDistribution.TryFromCandidates(cands, 0, 100.0, Options(), 2048, out var sparse, out double coverage);
        Assert.False(ok);
        Assert.Null(sparse);
        Assert.True(coverage < 0.999);
    }

    [Fact]
    public void CandidateDistributionRespectsTopKAndMinP()
    {
        float[] logits = { 4, 3.9f, 0, -1 };
        double total = logits.Sum(v => Math.Exp(v - 4));
        var cands = logits.Select((v, i) => new LogitCandidate(i, v)).ToList();
        bool ok = SamplingDistribution.TryFromCandidates(cands, 4, total, Options(topK: 2, minP: 0.5f), 2048, out var sparse, out _);
        Assert.True(ok);
        Assert.Equal(2, sparse!.Probabilities.Count);
        Assert.Equal(0, sparse.ProbabilityOf(2));
    }

    [Fact]
    public void SpeculativeSamplingPreservesTargetDistribution()
    {
        var target = SamplingDistribution.FromLogits(new float[] { 1.5f, 0.5f, 0, -0.5f }, Options());
        var draft = SamplingDistribution.FromLogits(new float[] { 0, 1.0f, 0.25f, -1 }, Options());
        var rng = new Random(42);
        var counts = new int[4];
        const int trials = 60000;

        for (int i = 0; i < trials; i++)
        {
            int d = draft.Sample(rng);
            int token = SamplingDistribution.AcceptDraft(target.ProbabilityOf(d), draft.ProbabilityOf(d), rng)
                ? d
                : SamplingDistribution.Residual(target, draft).Sample(rng);
            counts[token]++;
        }

        for (int token = 0; token < counts.Length; token++)
        {
            double observed = (double)counts[token] / trials;
            Assert.InRange(observed, target.ProbabilityOf(token) - 0.01, target.ProbabilityOf(token) + 0.01);
        }
    }
}
