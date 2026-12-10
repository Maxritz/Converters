# Converters research code assessment

Reviewed the two original source archives and the current source under `tools/` and `experiments/`. The repository contains several independent experiments rather than a deployed inference engine. No ROCm/Vulkan speed result, transparent disk-backed inference, or universal exact speculative decoder is implemented.

## Findings in priority order

| Priority | Location | Finding and recommended change |
|---|---|---|
| P0 before integration | `tools/greedy_cpu.cpp:152–173,281–308` | Batched argmax is not a correctness oracle for serial greedy. The program compares complete outputs **after** the speculative run, which is appropriate for a benchmark but cannot protect a streaming API. Checkpoint restore replays already-accepted tokens without rechecking each of them; it repairs state, not equivalence. Keep baseline-only as the safe default until a backend-specific verifier passes parity, or serialize verification when parity is mandatory. Keep the failing prompt as a regression fixture. |
| P0 before distribution | `model-convert-vk.zip:gguf2vk/convert.py:116–154` | The writer catches tensor failures, writes only successful tensors, and returns success. This can happen on unsupported dense tensors as well as on intentionally unsupported MoE tensors. The custom tile layout also requires a matching runtime. Fail closed on incomplete conversion, publish atomically, and test actual tensor inventory and loader compatibility rather than nonempty output. |
| P0 before distribution | `bitnet.zip:gguf_bitnet/pack.py`, `convert.py` | Custom packed bytes tagged TQ2_0 are not stock TQ2_0; the stock decoder returned zeros on the archive probe. Its TQ1 path flattens expert dimensions and router exclusion misses the real GGUF router name. Retire the archive as a conversion path; use standard encoding and preserve layout. |
| P1 | `experiments/stream_disk.py:17–29,120–145` | The replay accepts any trace whose expert coordinates exist in the model. Its digest compares reads across policies, not against known-correct tensor slices, so a consistent offset/layout error or wrong model can pass. Bind traces to a GGUF hash and runtime revision, validate expert geometry, and test extracted slices against a trusted GGUF reader. The slot bound is not total RAM; no backend consumes the replay's buffers. |
| P1 | `tools/greedy_cpu.cpp:236–271`, `experiments/build_raaga_book.py` | A phrase book has no model/tokenizer identity; checking token ranges does not make IDs portable, and a wrong book may silently hurt acceptance. Version the format and bind it to model/tokenizer fingerprints. Keep this as an opt-in drafter, not a guarantee of speed or correctness. |
| P1 | `experiments/atlas_router.py:19–50` | `(phase // 3, phase % 3)` is an invertible re-encoding of flat phase. The categorical lookup has no factorized learning, so C_TALA alone cannot establish a hierarchy advantage over flat phase. H_TALA's anchor set is also fixed even when period discovery selects another period. Use learned/shared effects across subdivisions, matched capacity, and counterbalanced controls before drawing representation conclusions. |
| P1 | `tools/moe_tq1.py:32–75`, `tools/moe_topk.py` | The standalone tools are conservative about writes and retain supported tensor layout, but tensor-name matching is not architectural validation. Establish supported architecture/schema checks and test quantized-input failure cases. Top-k editing is an ablation that changes model semantics; same stored tensor bytes do not prove equivalent outputs. |
| P2 | `experiments/`, root `README.md` | Results are spread across dated files; no single install/build entry point or automated model-backed regression suite. Pin the Python and llama.cpp builds, document experimental versus supported paths, add manifests with hashes/config/backend and preserve expected failure cases. Report per-prompt results and warm/cold runs; overlapping windows are not independent observations. |

## What the evidence presently supports

- **Speculation:** CPU suffix copying is the strongest speed candidate, especially on repeated text. The model matrix has real passing smoke tests, not a parity guarantee. Falcon H1 needs state checkpoints, whose copy and replay can erase gains. No auto-drafter or live Tiny-LLM-Engine-x integration is shipped.
- **JEPA/rāga/tāla:** The useful software artifacts are an offline latent proposal test, a phrase-book drafter and an optional draft work cap. The latent objectives did not consistently beat token retrieval. Tāla reduced proposals in a small test; a matched fixed-cap control is still needed. Treat these as proposal policies, never as verification.
- **Expert prediction and streaming:** Previous same-layer routing beat the learned Atlas arms on the untrained sparse fixture. Direct reads demonstrated bounded expert payload buffering, but unnecessary reads outweighed reliable prefetch benefit in the tested cases. There is no disk-backed inference, process-RSS proof, or trained sparse-model speed claim.
- **Conversion:** Standard expert-only TQ1 preserved file structure and materially reduced size, but hurt Tiny-Moe generations. Top-1 is a useful sparse-ablation input; it is not a model upgrade without held-out quality evaluation. Falcon H1 and Tiny-Moe weights are not directly compatible.

## Validation in this review

- Eleven Python unit tests passed with `python -m unittest discover -s experiments -p 'test_*.py' -v` in the GGUF/NumPy environment.
- Reproduced the Tiny-Moe CPU divergence at generated token index 32. Fresh contexts with the same prefix and no rejected-state rollback yielded token 626 for serial and 1081 for a four-token batch, matching the live divergence. This isolates batch shape as sufficient for the observed failure, not the specific numerical kernel.

## Recommended next deliverable

A small CPU parity harness that runs general token fixtures and a corpus of full-model prompts, archives exact outputs/stops, and keeps the known batch-shape failure visible. Until the performance path is safe, develop the auto-drafter in shadow mode. Compare abstention, fixed caps, and latent/rhythm policies with matched proposal budgets. Keep expert streaming and conversion as separately gated experiments so they cannot confound decode results.
