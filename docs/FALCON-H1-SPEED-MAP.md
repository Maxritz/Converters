# Falcon-H1 CPU speed map

Reference: our **Falcon-H1-Tiny-Coder-90M Q4_K_M** llama.cpp benchmark. The attention and selective state-space (SSM) paths below are conceptual branches of a hybrid layer, not a claim that each branch runs concurrently. The exact backend execution order and fusion must be checked with a trace.

```mermaid
flowchart TD
    A[Standard GGUF: packed weights + tokenizer + optional policy] --> B[Load or map weights; select CPU kernels]
    P[Input text] --> T[Tokenize / reuse exact prompt prefix]
    B --> E[Token embedding lookup]
    T --> E
    E --> N[Hybrid layer: normalize and project]
    N --> K[Attention: read and append KV]
    N --> S[SSM: update convolution and recurrent state]
    K --> M[Combine branches; residual and FFN]
    S --> M
    M -->|Next layer| N
    M -->|Final layer| O[Final norm + vocabulary projection]
    O --> G[Target argmax / EOG]
    G -->|Stop or budget| Z[Return committed output]
    G -->|Continue| D{Draft worth verifying?}
    D -->|No| E
    D -->|Yes: up to B-1 extra IDs| V[Checkpoint sequence; submit candidate block]
    V --> E
    G -. Block verification .-> C[Commit matching prefix; restore and replay on rejection]
    C -. Committed IDs and next target token .-> D
```

**Reading the loop:** Prefill runs the prompt as a batch. Ordinary decode feeds one new ID at a time. Speculative decode feeds the already-known next token plus guessed IDs and requests intermediate logits for verification. The diagram abstracts the scheduler; on the block path, verification/commit happens before the next draft decision. Never stream unverified IDs. Attention KV and **both** recurrent buffers matter for rollback; deleting KV alone is not a rollback strategy for H1.

| Where | Candidate | Why it might help | Evidence / risk |
|---|---|---|---|
| Load and placement | Separate cold-load and warm benchmarks; mmap or keep weights resident; tune CPU threads and affinity | Avoid page faults, copies and thread overhead | Measure load and RSS separately; resident memory is not weight size. |
| Embedding lookup | Compare Q4/Q8 rows and benchmark gather separately from head | Less traffic per gather; improved low-bit support can matter | Usually touches one token row per decode step; unlikely to be the biggest win if the rest of the model dominates. Changing precision can move logits. |
| Projection + FFN | Stock packed Q4 kernels first; inspect dequant and temporary activation traffic; then try backend-specific tiling or fusion with identical weights | Reduce weight traffic or tensor materialization | Previous H1 direct packed C60 path was slower than stock and diverged. A repack must beat the stock kernel and preserve quality before scaling up. |
| Attention KV | Keep native reuse; try flash attention and FP16 vs native Q8_0 KV at long context | Reduce context-dependent traffic/capacity | Separate memory win from speed win. Previous CPU results are from other models; validate on H1. Never apply KV compression to recurrent state implicitly. |
| SSM and convolution | Profile state movement and kernel launches; test fused updates or backend-owned scratch reuse | Avoid materializing or copying state per token | The recurrent update is sequential in time unless the kernel implements a mathematically equivalent scan. Test batched and single-step numerics. |
| Vocabulary projection | Profile full logits and argmax first; test a faster packed head kernel or fused exact argmax | Dense readout can dominate short-context decode; fusion may avoid copying logits when only top-1 is needed | A top-k candidate shortlist without a proof or full-head fallback changes greedy output. Tied heads make head/embedding precision a joint change. |
| Draft policy | Plain trie or long confident blocks for repetition; shorten only after evidence of rejection | Reduce target calls and checkpoint frequency | Measured plain trie ~1.47–1.50× on two repetition prompts in the latest run, but some code slowed. Fixed tāla and latent gating sacrificed gains; leave off by default. |
| Verification and rollback | Measure state-copy and replay separately. Test saving or retaining only exact state needed at the accepted boundary under the backend contract | Fewer checkpoint bytes and fewer recomputed tokens | Highest-value speculative follow-up if copying dominates. Keep complete state and test forced rejection and recovery before benchmarking. |
| Prompt prefill | Reuse an exact cached prefix across requests; tune batch/microbatch independently of decode | Avoid rerunning shared prompt tokens and improve matrix utilization | Prefix key must include token IDs, model, positions and cache settings; hybrid state must also be reusable. No gain on a unique prompt. |

## Which experiments first?

1. **Profile the unchanged model at short and long context**: wall time for load, prefill, decode; per-op time for projections, SSM, attention and head; checkpoint bytes, replay time and peak RSS. This decides whether to optimize weight traffic, context traffic, or scheduling. Don't infer bottlenecks from GGUF size alone.
2. **Reuse the simple controls**: target-only, trie-only, gated trie. Compare fixed block sizes against a rollback-aware adaptive cap. Keep exact greedy IDs and stop positions as the acceptance gate. Include code, prose, repetition, real EOG inside a verified block, and forced rollback. A useful speculative block must save more target time than it adds in verification, checkpointing and replay.
3. **Only optimize the hottest model kernel**: preserve packed values and benchmark same-model end-to-end first. If batching pays but rollback doesn't, prioritize smaller state snapshots ahead of new weight encodings. If the head/FFN dominates even with no drafts, prioritize packed matmul instead.

For HIP/Vulkan later, use the same standard GGUF and workload, then profile placement, kernel eligibility, launches and device memory separately. CPU wins do not establish GPU wins. Keep GPU repacks, KV settings and speculative policy independently switchable.

Evidence: [CPU experiments review](CPU-EXPERIMENTS-REVIEW.md), [Falcon embedded-policy results](AMD-GGUF-COMPATIBILITY.md#cpu-result-falcon-h1-tiny-coder-90m-q4_k_m), [latent-gate follow-up](AMD-GGUF-COMPATIBILITY.md#cpu-follow-up-jepa-inspired-latent-retrieval-gate).

## 300× challenge: put every idea on a latency budget

Run `python -m experiments.speed_frontier experiments/falcon-h1-latent-gate-cpu.jsonl`. This replays timing arithmetic, **not new inference**. For the six 40-token Falcon traces, 300× implies **0.54–0.62 ms total**; measured prefill alone was **15.0–24.3 ms**. If decode were free and prefill unchanged, the optimistic request-level ceiling would be **6.9–11.1×**. Perfect block-8 speculation likewise offers at most about 8× fewer decode calls, not 8× faster kernels. On our repetition traces, 39→5 calls only yielded 1.47–1.50×, with 26.7 MB cumulative checkpoint copies. Don't multiply speedups that save the same work.

| Algorithm family | What would have to be true for it to help | Priority / equivalence |
|---|---|---|
| Exact full-response memoization | Same deterministic request, model/tokenizer, templates/options and stop conditions; secure per-tenant cache | Best shot at 300× **for warm hits**. Measure key construction, lookup, copy and hit rate; cold misses are ordinary inference. Not faster model execution. |
| Exact prefix-state reuse | Long common prompt; persist both KV and recurrent state, validate matching positions/config | High priority for warm shared prefixes; generation still costs time. Include state restore and memory pressure. |
| Verification/state geometry | Cheap shadow or copy-on-write state, retained accepted boundaries, or fewer/larger blocks | High priority for Falcon. Force early/middle/late rejection and compare replay IDs. COW only helps writes it can actually avoid. |
| Packed tiles, permutations, SIMD, fused operations | Same packed values, fewer cache misses/bytes and less launch or dispatch overhead | Profile, then benchmark the hottest operator with matched kernels. Layout locality is distinct from dropping weights. |
| ANN head search (clustering, trees, product quantization) | Pruning eliminates most vocabulary rows without expensive bound checks | If head is hot, test exact bounds first (e.g. dot-product upper bounds for clusters). If any candidate can beat current argmax, inspect it or fall back. Approximate shortlist needs separate quality evaluation. |
| Low rank, tensor decomposition, sparse/block routing, smaller/distilled models | Real reductions in multiplies or bytes **and** kernels that exploit the structure | Different approximation regime. Compare CE, correctness and latency against the unchanged model, not speculative parity. Geometry sweeps already found large error when skipping actual expert neurons; don't repeat shape catalogs without a measurable locality or error hypothesis. |
| Offline compilation / constrained outputs | Small bounded set of deterministic states or requests | May bypass most inference for that product workload, not general prompts. Report coverage and miss cost. |
| Continuous batching and multiple devices | Enough independent concurrent requests and sufficient bandwidth | Throughput track; report p50/p95 and per-request latency separately. Not a single-stream multiplier. |

Report three separate scoreboards: **cold novel exact latency**, **warm reused exact latency plus hit rate**, and **approximate quality vs speed**. For example, even an instantaneous cache needs at least 99.67% hits for a 300× reduction in mean latency when misses cost the baseline. Neither a cached hit nor an isolated fast kernel establishes 300× on novel prompts.

## Fresh CPU runs: block sizing, rollback timing, and recent-history indexing

Falcon Q4_K_M source MD5 `09d6bcff0df8470fac880b6d7a822087`, pinned llama.cpp `0bc838c75ca2daedab8791077f954a0b8eff0c15`, two threads, stock KV, 64-token cap, three paired repeats per cell. Run `python -m experiments.run_falcon_frontier RUNNER MODEL`. Prefill + generation ratios below exclude model/context initialization. Snapshot, speculative verification (including comparisons) and recovery (restore + replay) are timed separately. No EOS observed. All 63 completed pairs matched exact IDs and stop behavior, including target-only agreement across blocks within each sweep.

| Arm | Code | Repetition | Prose |
|---|---:|---:|---:|
| Fixed block 4 | 0.79× | 1.93× | 1.45× |
| Fixed block 8 | 0.66× | 2.05× | 1.63× |
| Fixed block 16 | 0.59× | 2.27× | 1.79× |
| Fixed block 32 | 0.66× | 1.64× | 1.36× |
| Adaptive cap (max block 16) | 0.73× | 2.01× | 1.46× |
| Fixed 32 rerun / recent partial path overlay | 0.65× / 0.56× | 1.64× / 2.32× | 1.39× / 1.86× |

The partial overlay accesses observed continuations shorter than the maximum block that the durable index would otherwise not index yet. On repetition it cut target decode calls from 25 to 4, with no rejection; on code it increased rollbacks from 6 to 10. Keep it opt-in. For fixed block 16 code, median snapshot/verification/recovery costs were 13.6/326.0/254.2 ms. Reducing snapshot time alone would not fix code. The native on-device checkpoint arm failed to save state on all three cases (`unexpectedly reached end of buffer`); do not infer an on-device performance result or silently fall back. [Main log](../experiments/falcon-h1-frontier-cpu.jsonl) · [Partial-index follow-up](../experiments/falcon-h1-partial-index-cpu.jsonl).

### Follow-up: stop drafting after rollback

Four different prompts, same model/settings, three paired repeats. `--holdout --arms partial32 breaker1 breaker2` compares unrestricted recent-history indexing against permanently stopping drafting after the first or second rollback. One rejection was enough: code **0.56→0.86×**, prose **0.65→0.89×**, repetition **2.35→2.39×**, mixed **1.54→1.51×**. On repetition and mixed the breaker never fired, so small timing differences are not policy gains. Two rejections cost more on code and prose. `--holdout --arms breaker1 probe_breaker` adds a two-token initial probe with adaptive growth: code **0.93→0.97×**, prose **0.89→0.97×**, repetition **2.71→2.30×**, mixed **1.57→0.98×** in that separate run. Mixed had a rejection only with the probe, so it disabled an otherwise profitable workload. Don't pool absolute times across the two runs. All **60/60 pairs** matched original greedy IDs and stop flags; no EOS was observed. [Circuit-breaker logs](../experiments/falcon-h1-breaker-cpu.jsonl) · [Probe follow-up](../experiments/falcon-h1-probe-breaker-cpu.jsonl).

### Distinct proposer algorithms

Same four evaluation prompts as the breaker follow-up, not a new prompt split. Run `--holdout --arms breaker1 suffix32 period32 markov32 consensus32` with the same benchmark runner. All arms use block 32 and the first-rejection breaker. Compared trie vs latest suffix copy, explicit periods (three cycles observed, period ≤16), variable-order Markov (orders 8→2, last 256 committed IDs, minimum two votes and 75% majority), and the common prefix of trie/Markov proposals. All 60 pairs matched; no EOS observed.

| Proposer | Code | Repetition | Prose | Mixed |
|---|---:|---:|---:|---:|
| Trie | 0.87× | 2.34× | 0.91× | 1.56× |
| Suffix copy | 0.95× | 1.71× | 0.89× | 1.59× |
| Periodic | 1.00× | 2.84× | 1.01× | 0.87× |
| Markov | 1.07× | 2.93× | 1.18× | 1.01× |
| Trie/Markov agreement | 0.96× | 2.43× | 1.16× | 1.03× |

Markov abstained on code, so 1.07× is timing variation, not a code gain. On repetition it verified all 62 proposed IDs in two target calls. On mixed it missed most of the gain: four accepted vs trie’s 37. The period detector falsely extrapolated the mixed prompt. [Raw timings and IDs](../experiments/falcon-h1-proposers-cpu.jsonl).
