# Predict nonresident experts, not merely routes

Run `OPENBLAS_NUM_THREADS=1 python -m experiments.bench_expert_miss_prediction experiments/atlas-qwen3moe-traces` with NumPy. Fit one ridge head per layer on six existing trace files; test on four disjoint files (4,592 layer events). Inputs: previous layer's actual route for the current token, last route at the upcoming layer, causal EMA of that layer, and a bias. Router labels are never inference inputs for that same event except for the explicit oracle. Ridge coefficient 16; score thresholds 0.50 and 0.65 are heuristics, not calibrated probabilities. The test is a prefetch replay, not fresh model inference or physical SSD timing.

Sweep 16/20/24/28 demand LRU slots **per layer**, with 1/2/4 additional staging slots identical across predictors at each budget. Filter resident experts before ranking. Stage without eviction; only demand admits; start each document cold. Evaluate useful reads, late demands under optimistic full overlap, extra unused reads, and stages with unresolved misses. Equal-size expert bundles assumed. Fixed staging is part of the memory budget, not free memory. This is not a global SSD cache simulation or proof of single-copy allocator behavior.

At 20 resident + 2 staging slots: no prefetch 2.55 exposed misses/layer; previous token and popularity 2.03; EMA 1.78; ridge 1.66; threshold .50 1.74; .65 1.91; oracle 1.05. Ridge won raw recall in all 12 budget/capacity cells but its unused reads add 43.9% to baseline read count in this cell, compared with 17.2% at threshold .65. This explains why high route precision does not translate to useful SSD traffic. A deployment test needs predictor overhead, queue delay, bytes, completion before deadline, demand priority, arena residency and exact token/stop parity. Measure synchronous demand-only, matching-budget prefetch, and offline oracle under actual memory pressure. Keep routes fixed; stage by `(layer,expert)` and promote useful buffers rather than copying or admitting speculative misses automatically.

## Real file reads: bounded single-copy arena

`OPENBLAS_NUM_THREADS=1 python -m experiments.bench_expert_stream_arena experiments/atlas-qwen3moe-traces --tokens 12 --repeats 2` ran 144 replays (4 traces × 3 gaps × 2 repeats × 6 arms), 336 layer events each. Every demand consumed the bundle with the expected layer/expert tag. The file contains 112 MiB of generated tagged 128-KiB bundles, **not model weights**. Linux `preadv` into aligned `mmap` buffers, `O_DIRECT` on the arena arms, buffered reads on a separate warm-cache control. A staged hit promotes its existing slot without copying. One worker, queued wrong reads canceled at deadline, an in-flight read cannot be preempted. Same 616-slot (77 MiB) userspace allocation in every arm: demand can use 22 slots/layer; prefetch uses 20 + 2 globally in-flight; `arena_reserved` uses only 20 for demand. The OS cache is **not** capped by this userspace budget. Reported bytes are bytes returned by read calls, not device counters. Synthetic sleep gaps are requested windows, not measured model compute; no GPU, model tokens/s, or physical device speed is claimed.

Median elapsed ms (eight runs per cell):

| Read policy | No gap | 250 µs | 1 ms | Read MB at 250 µs |
|---|---:|---:|---:|---:|
| Buffered, warm OS cache | 82.3 | 204.9 | 462.3 | 168.6 |
| Direct demand, all slots | 227.0 | 363.4 | 611.6 | 168.6 |
| Direct demand, staging reserved | 262.9 | 386.5 | 645.5 | 198.0 |
| Direct EMA prefetch | 275.7 | 372.3 | 625.8 | 251.4 |
| Direct ridge ≥0.65 prefetch | 287.4 | 382.2 | 630.0 | 219.2 |
| Direct oracle prefetch | 270.6 | 318.9 | 592.8 | 198.0 |

At 250 µs ridge beat reserved demand slightly but lost to using the slots for demand residency. It reduced the demand-service window from 224.0 to 217.1 ms vs full-residency demand, but spent 23.5 ms ranking/submitting and read 30% more bytes. Oracle saved ~12% elapsed at 250 µs but none with zero gap. This isolates the real tradeoff between keeping another expert resident and speculative staging; it doesn't establish a winner on a genuinely memory-constrained SSD or with actual expert computation. Next measure grouped real expert bundles under a kernel memory cap with simultaneous operator timing and compare against the strongest demand-only baseline. Raw: `experiments/qwen-moe-stream-arena.jsonl`.

## Part 15 follow-up: event-atomic cache policy

The uploaded `part-15-filtered-moe-streaming-deepseek-v4-qwen.md` distinguishes replay validity, demand replacement, scheduling, and model/precision changes. Its cited results are abstract-level author reports, not verified baselines. Following its replay warning, `python -m experiments.bench_expert_cache_atomic experiments/atlas-qwen3moe-traces` scores the entire expert set against pre-event residency before admitting anything. Reversing the expert list leaves every atomic result unchanged. These are per-layer demand caches with cold starts, direct service/bypass for experts not retained, no prefetch, no device timing. The future-next-use policy is an offline lookahead reference with demand-bypass, not deployed routing.

| Slots/layer | Sequential LRU | Event-atomic LRU | LFU | Recency-decayed frequency | Static pins | Offline next-use |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 3.84% | 38.40% | 44.89% | 45.04% | 37.98% | 48.56% |
| 16 | — | 76.76% | 76.85% | 77.18% | 62.72% | 83.99% |
| 20 | 81.54% | 84.37% | 85.51% | 85.88% | 73.49% | 90.31% |
| 24 | — | 90.59% | 91.05% | 91.27% | 81.68% | 93.60% |

With 16 active experts and 8 slots, sequential immediate admission can evict previous-event hits before use. Atomic replay corresponds to inspecting the whole router result and protecting its hits first; it is not a throughput bound or a retroactive correction to measured streamer timings. Use LFU/decayed frequency as real-I/O controls before changing the router. Teach the runtime to plan the full active set before admission; measure actual route reuse per model before testing Qwen3-30B or DeepSeek V4. Test multi-batch overlap separately from batch-1 latency and precision/route-changing methods separately from exact fetches. Raw results: `experiments/qwen-moe-cache-atomic.jsonl`.
