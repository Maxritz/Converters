# Qwen MoE ternary conversion: quality smoke test

Source: Qwen3-0.6B-MoE-A0.5B Q4_K_M, 416,548,640 bytes, SHA-256 `4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`. CPU llama.cpp `0bc838c75ca2daedab8791077f954a0b8eff0c15`, 2 threads, 512 context. This is post-training Q4→FP32→ternary requantization, not a trained BitNet model.

Used the repo's GGUF-safe `tools.moe_tq1` converter (extended for TQ2_0 and layer filtering), **not the original ZIP CLI unchanged**. The ZIP TQ1 path flattens values before packing; standard llama.cpp GGUF requires 256-wide blocks within each row. Qwen's gate/up rows are 1024 wide and down rows are 96 wide. Never pack across the down-row boundary to make them fit. `--keep-unaligned` preserves down weights; router, attention, embedding, and other nonexpert tensors remain in source form. Only the compatible selected gate/up weight tensors were changed.

| Arm | Saved file bytes | CE (nats/token) | Perplexity | Teacher-forced argmax retained |
|---|---:|---:|---:|---:|
| Original | 0 | 2.457 | 11.67 | 457/457 |
| TQ1_0, layer 27 only | 2,211,872 | 2.896 | 18.10 | 352/457 |
| TQ1_0, layers 24–27 | 8,847,392 | 3.072 | 21.59 | 300/457 |
| TQ1_0 gate/up, all 28 | 61,931,552 | 12.676 | 320,069.53 | 6/457 |
| TQ2_0 gate/up, all 28 | 53,674,016 | 12.676 | 320,069.53 | 6/457 |

Six fixed passages (457 scored tokens total) plus free greedy continuations capped at 32 tokens. Every converted arm diverged on every prompt within six tokens; both all-layer arms diverged immediately and visibly collapsed. Full TQ1/TQ2 had identical observed quality outputs, not identical file size. The baseline itself misses simple tasks, so this is a paired degradation probe, not a capability benchmark. No throughput claims or FP16-source conclusion.

Convert with `python -m tools.moe_tq1 original.gguf output.gguf --allow-requantize --keep-unaligned --format tq1_0` (or `tq2_0`; optionally `--layers 24 25 26 27`). Link `tools/eval_ternary_quality.cpp` against the pinned llama.cpp and run `python -m experiments.run_ternary_quality EVALUATOR original=original.gguf trial=output.gguf`. Logs: `experiments/qwen-moe-ternary-quality.jsonl`, `experiments/qwen-moe-ternary-selective-quality.jsonl`.
