# Performance roadmap

This fork is the home for these changes. The goal is to make T4Engine faster and easier to run on a range of systems, not only one server or GPU setup.

## Principles

- Hardware-agnostic where practical: detect capabilities, keep fallbacks, and use per-machine autotune profiles instead of hard-coding one machine's best settings.
- Resident-model performance first. SSD expert streaming is out of scope for now.
- Every optimization should be measurable: acceptance rate, drafted/accepted counts, prefill tok/s, decode tok/s, time to first token, and correctness checks.
- Experimental paths stay behind toggles until benchmarked.

## Priorities

1. **Sampled MTP**
   - Lossless speculative sampling for temperature > 0.
   - Phase 1: full-logits CPU acceptance behind `T4_MTP_SAMPLED=1`.
   - Phase 2: GPU top-k + logsumexp distribution extraction to avoid full-vocabulary host transfers.
   - Phase 3: adaptive draft length by temperature, acceptance, and workload.

2. **Prompt-lookup drafting**
   - Draft repeated code/JSON/text spans from earlier context and verify them with the existing speculative path.
   - Choose between MTP and prompt-lookup drafts using recent acceptance.

3. **Autotuning profiles**
   - Sweep safe kernel/env combinations on the user's machine.
   - Save the winning profile locally; do not assume one GPU, PCIe topology, driver, or thermal envelope.

4. **Prefix and conversation caching**
   - Persistent system-prefix snapshots.
   - Multiple conversation slots.
   - Optional disk-backed snapshots for long agent sessions.

5. **Host-path cleanup**
   - Reuse buffers in decode/speculative steps.
   - Reduce synchronization and thread wakeups.
   - Keep sampling and streaming overhead off the critical path.

## Later, only if targeting larger models

- Expert cache / CPU expert compute.
- KV-cache residency tiers.
- SSD streaming.

Those help models that do not fit in VRAM. They are not the first lever for a resident 35B-class MoE on dual GPUs.
