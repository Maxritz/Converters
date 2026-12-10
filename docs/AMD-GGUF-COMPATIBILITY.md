# One GGUF, two generations of AMD GPU

## Source review

- [ROCm/legacy-rocm-build](https://github.com/ROCm/legacy-rocm-build) is archived. Its README points to [TheRock](https://github.com/ROCm/TheRock). This is ROCm build/SDK infrastructure, not a model loader or a GGUF extension.
- [TheRock's target definitions](https://github.com/ROCm/TheRock/blob/main/cmake/therock_amdgpu_targets.cmake) register RX 6700/XT as `gfx1031`, RX 9060/XT as `gfx1200`, and RX 9070/XT as `gfx1201`. Registration does **not** establish that any particular packaged ROCm release and OS support that card.
- The current [llama.cpp HIP build](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hip/CMakeLists.txt) forwards `GPU_TARGETS`/`AMDGPU_TARGETS` to `CMAKE_HIP_ARCHITECTURES` if that variable is unset. Pin a tested runtime revision per machine and confirm its options. Building kernels for an ISA only works if the compiler and runtime recognize it.

## Changes worth testing in the file

1. **Use standard tensor types recognized by both pinned loaders.** Make `Q4_0` a compatibility candidate and `Q4_K_M` the stock comparison. Don't assume either has accelerated coverage for every operation. Compare Q8_0 as a higher-memory control. Generate from the same FP16/BF16 source, not Q4-to-Q4 requantization. Take an inventory of the *actual* types: a file preset does not guarantee every tensor uses that type.
2. **Tune token embeddings and output independently.** On an untied model keep the output head and body fixed while comparing Q4_0 vs Q8_0 input embeddings via [`--token-embedding-type` / `--output-tensor-type`](https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize). Confirm the output and body tensors are unchanged. Embedding lookup and vocabulary projection are different operations (`GET_ROWS` vs `MUL_MAT`); a tied model couples them. Run [`audit_gguf_embeddings`](../tools/audit_gguf_embeddings.py) before testing.
3. **Optional metadata, not executable content.** Do not add custom metadata for stock backends: they will not use it. Keep measured settings in a sidecar manifest keyed by model SHA-256, backend, device, driver and runtime revision.

## Leave outside the file

- Kernel binaries and backend-specific tiled/swizzled copies belong to the runtime. If repacking helps, cache the copy by model/tensor identity, backend, GPU ISA, kernel ABI and packer version. Retain standard tensor bytes as the fallback and measure extra VRAM and load time. GGUF alignment does not add stride padding within tensor rows.
- Don't bake `HSA_OVERRIDE_GFX_VERSION`, wave size, GPU target, or kernel choices into GGUF. Reporting a different ISA doesn't add instructions, libraries or code objects. Build and validate real `gfx1031` and `gfx1201` targets separately if one SDK can't cover both. For RX 580, start with dense Vulkan rather than assuming a usable modern HIP path.
- A reader that lacks the model architecture, tokenizer, MoE operations, or required GGML types cannot be fixed by renaming metadata. Use a compatible reader or a model both readers implement. For HIP MoE, test indexed expert matmul separately; a dense pass does not qualify MoE. Do not drop or flatten expert tensors to make a model load.

## Compatibility gate

First run the **same SHA-256 GGUF** on CPU, a working legacy HIP stack and a supported RDNA4 HIP stack. Run dense Vulkan independently where applicable. Log device selection and actual GPU offload/fallback, model load and peak VRAM, prompt-processing and decode speed, and reference loss/output drift. Check the embedding gather, output projection and, for MoE, routed matmul instead of trusting a successful process exit. Only advertise a single-file profile once both HIP stacks have actually passed. No hardware result is claimed here.

## Stock-backend levers, in test order

| Lever | Separate comparison | What it can leverage |
|---|---|---|
| Quant format and mixed precision | At fixed context, batch and offload: `Q4_0`, `Q4_K_M`, `Q8_0`; add `IQ4_NL` only after verifying both pinned backends' operator coverage. Inspect actual tensor types. | Different packed bandwidth, dequant cost, and kernel coverage. Lowest bits do not necessarily win. Retain higher precision on sensitive tensors only if held-out loss justifies it. |
| Device residency | Full offload vs largest viable partial offload; measure prompt and decode separately. Verify tensor placement from runtime logs/profiling. | Avoids CPU/device transfers; may be a larger win than a different nibble layout. |
| Flash attention and KV precision | At fixed context, flash off/on where eligible; then FP16 vs Q8_0 KV at the same context. If both work, separately test maximum context at fixed VRAM budget. | Reduces attention memory traffic or KV capacity cost. These are runtime settings, not weight encodings. Check actual kernel and greedy/quality drift. |
| Batch / microbatch | Sweep prefill separately from single-stream decode; repeat for multiple concurrent sequences if relevant. | Short decode is often bandwidth-bound; prefill may favor different kernels. Keep token count and prompt data fixed. |
| HIP graph capture | Compare `GGML_HIP_GRAPHS=ON/OFF` builds if supported by the pinned revision; report first-run and warmed latency separately. | Can reduce launch overhead independently of file format. |
| Vulkan shader/device path | Record physical device and driver plus subgroup, storage/compute features and cooperative-matrix capabilities. Compare validated drivers for the same device if available. Use `GGML_VULKAN_CHECK_RESULTS` in a separate diagnostic build, not for timing. | Shader selection is negotiated at runtime; a GGUF cannot enable unsupported device features. |

Use [llama.cpp's backend build options](https://github.com/ggml-org/llama.cpp/blob/master/ggml/CMakeLists.txt) and [existing benchmark commands](../GPU-TESTING.md). Freeze one baseline, change one variable at a time, and retest the winning combination because quant, batching and kernel selection interact. Compare time to first token, prefill tok/s, decode tok/s, peak VRAM and held-out loss. Profile embedding gather, output projection and attention before writing a layout patch; improve the operator that dominates the actual trace. If a repack beats stock, target an upstream backend optimization that consumes ordinary GGUF, not a fork-specific file.

## Optional rāga/tāla experiment: fewer target calls, not faster weights

The existing prototype uses rāga as a small token-ID phrase prior and tāla as a cyclic cap on proposal length. This is decoding policy, not an embedding transform. A GGUF could carry a bounded, versioned, tokenizer-bound phrase table and cap list as inert metadata; stock HIP/Vulkan runtimes won't execute it. Start with the existing external phrase book and an opt-in runner. Keep the kernels and GGUF identical in every arm and compare target-only, trie, trie+prior, trie+cap, and trie+both. Train/build priors on disjoint data. Measure exact greedy IDs/stops, whole-request latency, target calls, proposal acceptance, rollback cost and VRAM. Test actual stop during drafting and keep the policy off on parity or performance failure.

The [CPU review](CPU-EXPERIMENTS-REVIEW.md) already reports a negative result on hybrid Rot4 KV: combined rāga/tāla was 0.85× code, 0.98× repetition, and 0.97× prose vs undrafted, despite 36/36 matching the same hybrid-KV reference. This neither demonstrates speedup nor tests HIP/Vulkan. A clean follow-up should use stock FP16 KV first, measure batching/launch savings without confounding them with a custom codec, and only consider a metadata format after a backend-specific win.

### Embedded-policy prototype

With `gguf==0.19.0`, run `python -m tools.embed_draft_policy original.gguf policy.gguf BOOK --caps 3,2,2 --minimum 4`. Supply a book trained for that exact tokenizer; ID bounds are checked but the tool cannot infer the book's original tokenizer. The wrapper copies the tensors without requantizing and stores only a versioned schedule, confidence threshold, and phrase table. `tools/greedy_cpu.cpp` now understands `--embedded-policy` through llama.cpp's model metadata API. Without the flag, the metadata is inert. Link the runner against the desired llama.cpp build; the harness defaults to CPU, and `LLAMA_TEST_GPU_LAYERS=999` requests offload for HIP/Vulkan builds (confirm actual device and offload in logs).

Run `greedy_cpu policy.gguf "$PROMPT" 32 8 --embedded-policy` for exact within-file pairs versus target-only; also run `greedy_cpu original.gguf "$PROMPT" 32 8 --trie` for the stock-file baseline and plain-trie control. Compare the target-only result across files before attributing changes to the policy. Use identical backend, settings and prompts. Leave KV codecs, expert eviction, tensor rewrites and grafts as independent toggles; first establish the bundled policy on unchanged weights, then add one storage change at a time with its own target-only control. Do not combine approximate changes and claim exact speculative parity against the original model.

### CPU result: Falcon-H1-Tiny-Coder-90M Q4_K_M

Reproduce with `python -m experiments.run_embedded_policy_cpu RUNNER ORIGINAL.gguf`, using llama.cpp `0bc838c75ca2daedab8791077f954a0b8eff0c15` and source MD5 `09d6bcff0df8470fac880b6d7a822087`. Two CPU threads, stock KV, 40 tokens, block 8, recurrent checkpoint/replay, six evaluation prompts × three paired repeats. The frequency-selected phrase book was built from four separate prompts on this tokenizer (not the JEPA-selected Qwen book). All four wrapped GGUFs were checked for byte-identical tensor payloads and all 108 target-only ID lists and stop flags matched the original. No run exercised EOS. Times cover prefill + decode, not loading/context initialization.

| Arm | Exact pairs | Speed vs target-only |
|---|---:|---:|
| Embedded metadata disabled | 18/18 | 1.027× (timing control) |
| Plain trie | 18/18 | 1.075× |
| Gate | 18/18 | 1.069× |
| Gate + phrase prior | 18/18 | 1.089× |
| Gate + pacing | 18/18 | 1.048× |
| Full bundle | 18/18 | 1.050× |

Aggregate is geometric mean of per-prompt median paired ratios. The phrase prior produced identical proposal/accept/reject/call counts with or without the prior at matched pacing; don't credit timing noise as a phrase win. On repetition, full reduced 39 decode calls to 13–14, but plain trie reached 5. Short paced blocks copied ~70 MB cumulative checkpoint data per repetition run vs ~27 MB for plain trie, not peak RAM. Full improved repetition over target-only (1.10–1.13×) but lost to plain trie (1.41–1.47×); keep it opt-in. [Raw ID and timing logs](../experiments/falcon-h1-embedded-policy-cpu.jsonl).

### CPU follow-up: JEPA-inspired latent retrieval gate

`--latent-gate 0.95` adds a runtime veto after proposal/EOG trimming. It permits a draft only if an earlier committed occurrence has the same four IDs and continuation, and the hidden state immediately before its anchor has cosine similarity ≥0.95 to the current pre-anchor hidden state. Only committed/replayed states enter the history. This is a **latent retrieval gate**, not a trained JEPA predictor; no latent head was embedded in the GGUF. Reading hidden states can itself change execution cost, so the measured ratios include it against ordinary target-only.

Re-ran the same Falcon benchmark with the two new arms (`python -m experiments.run_embedded_policy_cpu ...`). All 144 pairs matched exactly; all target-only outputs matched the original; no EOS observed. Geometric means of six per-prompt median paired ratios: gate **1.132×** → gate + latent **1.060×**; full **1.029×** → full + latent **1.018×**. Rollbacks fell from 9→6 and 6→3 respectively across 18 pairs per arm. The latent gate blocked 87/132 candidate blocks in the gate-only arm and 57/183 in the full arm. On the two repetition prompts, adding latent gating to the gate-only arm dropped 1.48–1.49× to 1.20× despite neither arm rolling back. The gate removed profitable drafts, so keep it off. [Raw logs](../experiments/falcon-h1-latent-gate-cpu.jsonl).
