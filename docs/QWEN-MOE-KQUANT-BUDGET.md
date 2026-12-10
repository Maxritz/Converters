# Qwen3 MoE: byte-matched K-Quant allocation test

Reassembled the original Q4_K_M (416,548,640 bytes; SHA-256 `4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`). Pinned llama.cpp `0bc838c75ca2daedab8791077f954a0b8eff0c15`, CPU, two threads and stock KV. `python -m experiments.build_qwen_kquant_trials ORIGINAL OUT_DIR LIBGGML_BASE` uses native ggml Q2_K/Q3_K packing on dequantized FP32 from the source. It restricts edits to 56 compatible expert gate/up tensors and checks every output tensor name/type/shape and hashes every unchanged tensor. 96-wide down rows, router, embedding and all other tensors are preserved. `general.file_type` is omitted for the mixed-format files; actual GGML tensor types are explicit.

Budget test: all matched artifacts were **404,014,848 bytes**. The spaced control quantizes 30 evenly spaced tensors to Q3_K; the Q3 proxy arm picks 30 using normalized tensor squared error; the Q2 proxy arm picks 17 using the same measure. An unrestricted exact-budget DP returns exactly the Q3 proxy assignment, not a distinct model. The DP uses only a weight-loss proxy, **not RCO**, and the weight encoder is ordinary native ggml, **not GSQ**. Both research pipelines remain untested here.

| Variant | File size (decimal MB) | 457-token smoke CE | 1,843-token prose CE | Prose top-ID agreement |
|---|---:|---:|---:|---:|
| Original | 416.55 MB | 2.4566 | 4.0713 | reference |
| Evenly spaced Q3_K | 404.01 MB | 2.5276 | — | — |
| Proxy-selected Q3_K / unrestricted DP | 404.01 MB | 2.4551 | 4.1360 | 1476/1843 |
| Proxy-selected Q2_K | 404.01 MB | 2.6914 | — | — |
| All eligible Q3_K | 393.15 MB | 2.4981 | 4.1619 | 1374/1843 |

CE is in nats/token, lower is better. Prose windows: 900 characters at normalized offsets 20k/50k/90k/130k in [Moby-Dick](https://github.com/GITenberg/Moby-Dick--Or-The-Whale_2701/blob/master/2701.txt) and [Pride and Prejudice](https://github.com/GITenberg/Pride-and-Prejudice_1342/blob/master/1342.txt). File hashes in the log. Prose PPL: 58.63 / 62.55 / 64.19 for original / selected Q3 / all Q3. On smoke generation selected Q3 matched 2/6 full continuations; all Q3 diverged on every prompt; no EOG observed. This is not an exact swap or a speed benchmark. Same-size Q2 was worse on the smoke suite, and the selected Q3 model did not stay at baseline quality on separate prose. Logs: `experiments/qwen-moe-kquant-{assignments,quality,prose-holdout}.jsonl`.
