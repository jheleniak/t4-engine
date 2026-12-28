# T4Engine Sampled MTP Design

Status: Phase 1 implemented locally in John's fork working tree, Dec 28, 2026; not committed, pushed, built, or DL360-tested yet.
Goal: keep MTP speculative speed for temperature > 0 without changing the sampled output distribution.

## Problem

Current server gate in `OpenAiServer.cs`:

```csharp
bool useMtp = mtp != null && mtp.HasMtp && mtp.MtpEnabled
    && state.Opts.MtpEnabled
    && temperature <= 0f
    && repeatPenalty == 1.0f;
```

MTP therefore runs only for greedy decoding. Any temperature above 0, even 0.01, falls back to one-token-at-a-time generation. Independent dual-T4 logs on Dec 28, 2026 showed 97.6 tok/s at temperature 0 and about 44-45 tok/s at temperature 1.0, matching this gate.

The limitation is not fundamental. It exists because `SpeculativeStepGreedy` only exchanges argmax tokens:

- draft: best token, best logit, second-best logit;
- verify: batched argmax per position;
- accept: draft token equals target greedy token.

Temperature sampling needs probabilities. The correct generalization is speculative sampling.

## Design principles

1. **Lossless by default.** Sampled MTP must produce the same distribution as ordinary sampling with the same temperature, top-p, top-k, min-p, repeat penalty, and seed semantics.
2. **No silent approximation.** Any faster approximate mode must be opt-in and named as approximate.
3. **Greedy path stays untouched.** Temperature 0 and top-k 1 keep the existing fast argmax path.
4. **CPU acceptance first.** Implement correctness with host-side distribution math before writing custom GPU top-k/logsumexp kernels.
5. **Measure before optimizing.** Log draft count, accepted count, acceptance rate, distribution-transfer time, and end-to-end tok/s by temperature.

## Sampling model

Define two distributions at each speculative position:

- `q(x)`: draft distribution from the MTP head.
- `p(x)`: target distribution from the main model after all server sampling transforms.

Important: `p(x)` is not raw softmax. It must include, in the same order as `SampleNext` today:

1. repeat penalty over the recent-token window;
2. temperature scaling;
3. top-k truncation;
4. min-p truncation;
5. top-p truncation;
6. renormalization over kept candidates.

`q(x)` may be simpler. It only needs to be a known proposal distribution. Recommended first version: temperature-scaled softmax over draft logits, optionally truncated to the same top-k/min-p/top-p candidate rules for acceptance efficiency. Repeat penalty should not be applied to `q` initially; it belongs to target `p`, and the acceptance math handles the difference.

For each drafted token `x` sampled from `q`:

```text
accept with probability min(1, p(x) / q(x))
```

If rejected, sample the replacement token from:

```text
r(x) = norm(max(0, p(x) - q(x)))
```

If every draft token is accepted, sample one bonus token from the final target distribution `p_last(x)`.

This is standard speculative sampling and is distribution-preserving when `p` and `q` are exact.

## Proposed API

Add sampling options and result types beside `IMtpEngine`:

```csharp
public sealed record SamplingOptions(
    float Temperature,
    float TopP,
    int TopK,
    float MinP,
    float RepeatPenalty,
    int[] RecentTokens,
    int Seed);

public sealed record SpeculativeStepResult(
    int[] Tokens,
    int DraftCount,
    int AcceptedCount,
    bool Rejected,
    double DraftMs,
    double VerifyMs,
    double DistributionMs);

public interface IMtpEngine
{
    bool HasMtp { get; }
    bool MtpEnabled { get; set; }
    int LastDraftCount { get; }
    int LastAcceptedCount { get; }
    int[] SpeculativeStepGreedy(int curTok, int maxDraft, int eos0, int eos1 = -1);
    SpeculativeStepResult SpeculativeStepSampled(
        int curTok,
        int maxDraft,
        SamplingOptions sampling,
        Random rng,
        int eos0,
        int eos1 = -1);
}
```

Server selection logic:

```csharp
bool deterministic = temperature <= 0f || topK == 1;
bool useGreedyMtp = mtpAvailable && deterministic && repeatPenalty == 1.0f;
bool useSampledMtp = mtpAvailable && !deterministic && sampledMtpEnabled;
```

Note the `topK == 1` improvement: top-k 1 is deterministic even when temperature > 0, so it should be eligible for greedy MTP when repeat penalty is neutral. If repeat penalty is active with top-k 1, either keep fallback or route through sampled MTP with a one-token target distribution.

## Phase 1: correctness-first full-logits implementation

Use existing full-logits access where possible.

### Draft phase

For each draft position:

1. Run MTP draft step without fused argmax-only shortcut.
2. Read draft logits for that position.
3. Build `q` on CPU.
4. Sample draft token from `q`.
5. Store draft token, `q` candidate map, and `q(x)` for the sampled token.
6. Stop drafting on EOS, max draft, or low expected acceptance.

Data concern: vocab is about 248k. One float logits row is about 1 MB. Five draft rows plus six verify rows is about 11 MB per speculative step if copied naively. That may still be useful for correctness and low-temperature coding, but transfer plus CPU softmax could erase gains at high acceptance. Phase 1 is for proving math and measuring overhead, not final performance.

Optimization within Phase 1: store only candidate tokens above a probability floor plus exact `q(x)`, `p(x)`, and tail masses needed for residual sampling. Do not truncate in a way that changes distribution unless tail handling is exact.

### Verify phase

1. Run existing small-batch verify for `[curTok, draft1, draft2, ...]`.
2. Read target logits for every verify row.
3. For each row, build `p_i` using the correct recent-token history for that position.
   - History must advance as drafted tokens are tentatively accepted.
   - Repeat penalty window is last 64 generated tokens in current `SampleNext`; preserve that behavior.
4. Walk positions left to right:
   - if draft accepted, keep it and continue;
   - if rejected, sample replacement from residual, truncate after replacement, roll back engine state to kept length;
   - if all accepted, sample bonus token from final row.
5. Reuse existing rollback/sync machinery with `nKept = 1 + accepted` plus replacement/bonus handling carefully defined.

State rule: the returned token sequence must match engine position after rollback. Add assertions in debug builds: `engine.Pos == oldPos + returnedTokens.Length` after the step, accounting for the server's existing pending-token convention.

### EOS and stop handling

- If a draft token is EOS, stop drafting after it.
- Acceptance math still applies to EOS; do not force-accept EOS.
- If replacement or bonus token is EOS, return it and let server finish logic handle stop.
- Stop strings remain server-side; speculative tokens may overshoot a stop string exactly as greedy MTP can today. Keep existing behavior unless separately fixed.

### RNG and seed behavior

- Use the request RNG passed from server.
- Draw order must be deterministic for a given seed and draft sequence: draft sampling draws, acceptance draws, residual/bonus draw.
- Document that sampled MTP with a seed will not match non-MTP token-for-token, even though distribution is the same. Seed reproducibility is within the same execution path and settings.

## Phase 2: top-k distribution transfer

After Phase 1 proves correctness, reduce transfer and CPU work.

Add a GPU kernel for batched candidate extraction:

```text
q4_topk_logsumexp(logits[m, vocab], k) -> ids[m,k], logits[m,k], logsumexp[m], max[m]
```

Recommended `k`: 128 initially, configurable 32-512.

For TP=2, each GPU owns a vocab shard. Each rank returns its local top-k and local logsumexp; CPU merges shards. Candidate union size is at most `2k` per row. This is enough for exact `p(x)` and `q(x)` when the sampled draft token is in the union; if it is not, its exact logit must still be fetched or computed.

Exactness requirements:

- Include sampled draft token logit in both draft and target rows even if outside top-k.
- Include tail probability mass for residual sampling.
- If residual sample falls in tail, need a correct tail sampler. Options:
  - fall back to full-logits row for that position;
  - increase k until tail mass is negligible and document approximation;
  - implement GPU residual sampling over full vocab.

Preferred: full-logits fallback only on tail residual draws. That keeps exactness while making common case fast.

## Phase 3: adaptive draft length for sampling

Current greedy confidence uses top1-top2 margin. For sampling, expected acceptance depends on overlap between `p` and `q`, unknown before verify. Use draft entropy and top probability as proxies:

- low temperature / low entropy: draft up to 5;
- high temperature / high entropy: draft 1-3;
- stop drafting when cumulative estimated acceptance falls below threshold;
- adapt per request from observed acceptance rate.

Initial heuristic:

```text
if temperature <= 0.2: maxDraft = 5
else if temperature <= 0.7: maxDraft = 3
else: maxDraft = 2
```

Then tune from DL360 benchmarks. Coding-agent traffic likely lives at temperature 0-0.2, where sampled MTP should retain most greedy benefit.

## Server and configuration changes

Add options, default off until benchmarked:

```text
T4_MTP_SAMPLED=0|1
T4_MTP_SAMPLED_TOPK=128
T4_MTP_SAMPLED_MAX_TEMP=2.0
```

Request-level override can come later. Do not expose approximate mode in v1.

Also fix small gate issues:

- `topK == 1` deterministic path;
- repeat-penalty comparison with epsilon after option normalization;
- skip MTP prefill catch-up when request will not use MTP, if cache-state semantics allow;
- log `mtp_mode=greedy|sampled|off` and rejection reason in request log.

## Tests

Unit tests, no GPU required:

1. Acceptance math with known `p` and `q` distributions.
2. Residual distribution sums to 1 and matches `norm(max(0,p-q))`.
3. Bonus-token path when all drafts accept.
4. Rejection at first, middle, and last draft positions.
5. Repeat penalty history advances across tentative drafts.
6. Top-p/top-k/min-p target distribution matches existing `SampleNext` candidate selection.
7. EOS draft, EOS replacement, EOS bonus.
8. Seed reproducibility within sampled MTP path.
9. Distribution test: many synthetic trials, chi-square or total-variation check against target `p`.

Integration tests on DL360:

1. Temperature 0 greedy output unchanged.
2. Temperature 0.2/0.7/1.0 sampled MTP vs non-MTP distribution sanity on fixed prompts.
3. Tool-call JSON validity at temperature 0, 0.2, 0.7.
4. Long generation 4k tokens, no state drift, no rollback corruption.
5. Multi-turn cache reuse after sampled rejection.
6. Soak test with mixed temperatures.

## Benchmarks

Report separately by temperature: 0, 0.2, 0.7, 1.0.
Report repeat penalty: 1.0 and a common non-neutral value.
Workloads: short chat, Python generation, code edit, JSON/tool call, long reasoning.
Metrics: decode tok/s, prefill tok/s, TTFT, draft count, accepted count, acceptance rate, distribution ms/step, rollback count, GPU temp/power.

Success criteria:

- Temperature 0.2: at least 80% of greedy MTP decode speed on code workloads.
- Temperature 0.7: clearly above non-MTP baseline, target 60+ tok/s dual T4 if acceptance cooperates.
- Temperature 1.0: no slower than non-MTP; adaptive draft length should prevent negative speedup.
- No correctness regressions in tool calls or multi-turn state.

## Risks

- Full-logits transfer may make Phase 1 slower than baseline at high temperature. That is acceptable if measured and gated.
- TP vocab sharding complicates exact distribution merge.
- Repeat penalty and truncation transforms must match server sampling exactly, or distribution preservation claim fails.
- Rollback state bugs are the highest risk: KV, GDN state, PLE writes, conv writes, MTP sync, live-token cache.
- Draft head quality at high temperature may be poor; adaptive draft length is essential.
- No upstream license was found as of Dec 27, 2026. Keep fork work private/local unless licensing is clarified before redistribution.

## Implementation order

1. Extract shared sampling-distribution builder from `SampleNext`; unit test it.
2. Add `topK == 1` greedy MTP eligibility.
3. Add sampled MTP API and Phase 1 full-logits path behind `T4_MTP_SAMPLED=1`.
4. Add metrics/logging.
5. DL360 correctness and benchmark run.
6. Add GPU top-k/logsumexp candidate extraction.
7. Adaptive draft length tuning.
8. Decide whether to propose upstream after license/maintainer response.

## Open questions

- Should sampled MTP be enabled by default after benchmarks, or remain opt-in?
- What temperatures does John's coding agent actually use? If mostly 0-0.2, Phase 1 may already be enough.
- Is exact distribution preservation required, or is an opt-in approximate low-temperature mode acceptable for speed?
- Should repeat penalty apply to draft proposal `q` to improve acceptance when penalty is strong?
