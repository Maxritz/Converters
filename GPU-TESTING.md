# GGUF quantization experiments on AMD

For measured CPU results and the experts-only TQ1_0 experiment, see [experiments/README.md](experiments/README.md).

## Sandbox results

No AMD GPU device nodes (`/dev/dri`, `/dev/kfd`) were exposed, so no Vulkan or HIP throughput, VRAM, or model-quality measurements were made. The linked Drive folder was inventoried, but its models were not staged or tested. `bitnet.zip`'s bundled `check_convert.py` stops at `os.chdir("G:/bitnet")` on Linux; this is a test portability issue, not a conversion result.

The archived Vulkan converter suite reported **37 passed, 0 failed** with Python, NumPy 2.4.6 and gguf 0.19.0 on the synthetic fixture below. Native mode reversed the layout of both 2-D F32 tensors byte-for-byte. All three conversion modes (`q8_0`, `q4_0`, `native`) skipped the 3-D expert tensor, wrote an incomplete GGUF and still passed their integration checks. Those checks only require a successful return code and a nonempty file; they do not establish that the output can be loaded. No real-file K-quant coverage was obtained.

```sh
python -m venv .venv
. .venv/bin/activate
pip install numpy==2.4.6 gguf==0.19.0
scratch=$(mktemp -d)
unzip -q model-convert-vk.zip -d "$scratch"
python - "$scratch/fixture.gguf" <<'PY'
import sys
import gguf
import numpy as np
w = gguf.GGUFWriter(sys.argv[1], 'llama')
w.add_embedding_length(256)
w.add_head_count(4)
a = np.random.default_rng(42).normal(size=(33, 256)).astype('float32')
w.add_tensor('blk.0.attn_q.weight', a)
w.add_tensor('blk.0.ffn_up_exps.weight', np.stack([a, a]))
w.add_tensor('blk.0.ffn_gate_inp.weight', a[:2])
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
PY
python "$scratch/gguf2vk/test_gguf2vk.py" "$scratch/fixture.gguf"
```

## Hardware baseline before custom kernels

Keep GGUF and test standard tensor quants first. Use the same llama.cpp revision and the same files on each backend. Start with the Drive folder's existing Tiny-LLM `Q4_K_M`, `IQ4_XS`, and `Q5_K_M` variants as a smoke test (verify common model provenance). Then use a representative model that stresses the card's actual VRAM and bandwidth. Generate new standard variants from the same F16/BF16 source if available, not by requantizing a low-bit file. Include `Q4_0` as an additional kernel baseline if you can generate it from that source.

| Card | Test order |
| --- | --- |
| RX 580 | Vulkan first; verify the selected device is the RX 580, not a software Vulkan implementation. |
| RX 6700 XT | Vulkan baseline, then HIP only after validating the installed ROCm build and driver against the exact device. |
| RX 9070 XT | Vulkan and HIP, using a ROCm release that supports the device on the chosen OS. |

From a llama.cpp checkout with the respective compiler/SDK installed:

```sh
cmake -S . -B build-vk -DGGML_VULKAN=ON
cmake --build build-vk --config Release --target llama-bench llama-perplexity -j
cmake -S . -B build-hip -DGGML_HIP=ON
cmake --build build-hip --config Release --target llama-bench llama-perplexity -j

build-vk/bin/llama-bench --list-devices
build-vk/bin/llama-bench -m "$MODEL" -ngl 999 -p 512 -n 128 -r 5 -o json > vulkan.json
# Repeat with build-hip/bin/llama-bench for the HIP run and a distinct output path.
```

On multi-GPU machines select the exact device with `--device` using the listed identifier. Record backend/device, driver/runtime, commit, quant, VRAM, and offloaded layers from logs; a CPU fallback is not a GPU result. Compare prompt-processing and generation tok/s separately. If full offload fails, report it separately and compare partial offload at identical settings. Check quality with `llama-perplexity` on the same held-out text, plus task examples; a smaller file alone is not a win.

## MoE and custom layouts

- The archived Vulkan layout is not a standard GGUF weight layout, even when it advertises standard Q4_0/Q8_0 types. Do not use these outputs with a stock runtime. Implement explicit layout dispatch and fail closed on unsupported tensors before benchmarking. Native tiling needs separate kernel work for Vulkan and HIP.
- Use `Tiny-Moe.Q4_K_M.gguf` for load/routing checks and the Qwen MoE for a more substantial run once weights and a compatible runtime are available. For an experts-only ternary experiment, preserve routers (explicitly include `ffn_gate_inp.weight` in preservation checks), shared weights, and original expert dimensions. Verify preserved tensors bitwise and compare top-k routing and model quality. The archived BitNet router matcher does not recognize `ffn_gate_inp.weight` by name.
- Start with standard TQ1_0 block encoding only if the selected runtime correctly handles that type for expert matmul, not merely dense matmul. The archive also has a custom per-tensor-scale path; do not infer stock compatibility from its quant type tag. Post-training ternary conversion is not equivalent to training a BitNet model, and may lose quality or run slower despite the smaller weights.
