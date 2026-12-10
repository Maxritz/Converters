# AMD model storage and embedding experiment

Change the physical encoding first, not the learned embeddings. An arbitrary vocabulary or hidden-channel reorder is not a storage-only change unless all consumers are adjusted. Keep the original GGUF canonical and keep token IDs, model dimensions, tying, and MoE routing unchanged in the first experiment.

## Separate the questions

| Question | A/B experiment | Pass criterion |
|---|---|---|
| Do embedding bits matter? | At fixed body quantization from one FP16/BF16 source, compare token embedding Q4_0, Q8_0 and FP16. Keep an untied output head fixed. For a tied head, label it as a joint embedding/output change and count the shared storage once. | Validation CE/retrieval within a predeclared bound; report greedy-ID and EOG drift, selected token row errors, VRAM, PP and TG. |
| Does output-head precision matter? | On an untied model compare head Q4/Q8 with fixed embedding and body. | Report logits/CE as well as timing; greedy parity is not expected merely because it loads. |
| Does layout help an unchanged quant? | Use the same packed values and compare the stock backend against its native repack or an explicitly versioned kernel-specific cache. Include load/repack time and extra peak memory. | Verify tensor or kernel parity first, then require an end-to-end improvement over the stock GPU backend, not over CPU. |

`python -m tools.audit_gguf_embeddings MODEL.gguf` reports on-disk embedding/head row geometry and expert tensor count. It does not infer backend kernel eligibility. A 1,024-wide Q4_0 row is 576 bytes, but a 768-wide row is 432 bytes; rounding the latter to 448 inside a GGUF row would corrupt standard addressing. If an AMD kernel needs a padded tile, apply padding in a backend-owned buffer with explicit strides, not in the canonical GGUF. Keep scale data with its quantization blocks unless a measured kernel benefits from a separate stream.

## Backend boundaries

- **ROCm/HIP:** test dense and MoE separately on actual RX 6700 XT and RX 9070 XT where the installed ROCm build supports the device. Record GPU target, offloaded tensors/layers and CPU fallback. For MoE, preserve expert-axis layout and routes in the reference; profile selected-expert matmul before building a custom packer.
- **Vulkan:** dense only for this effort (RX 580, RX 6700 XT, RX 9070 XT). Query backend support on the card; do not assume shader quant/kernel availability from a GGUF type name. The archived converter uses a custom layout and can silently omit 3-D experts; do not use it to generate a stock GGUF.
- **CPU:** verify each stock-format variant loads and report a quality baseline. A GPU run must distinguish prompt processing, single-stream decode and larger batches, and verify actual device selection. No GPU node is exposed in the development sandbox.

First hardware run: one dense model with an untied head and common FP16/BF16 provenance, fixed Q4 body, Q4 vs Q8 embedding, using the same llama.cpp revision on Vulkan and HIP. Use that result to decide whether embedding precision is worth pursuing before writing a new format. See [GPU testing](../GPU-TESTING.md) for the baseline commands.
