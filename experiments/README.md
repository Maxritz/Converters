# CPU quantization experiments

llama.cpp `482857768a2be47cad783f5df6a247af8e33aa57`, Intel Xeon virtual CPU, four threads, three repetitions, no GPU offload. Weights are deterministic and untrained, so these are kernel and loader smoke tests, not quality tests or predictions of AMD GPU performance.

## Matched MoE results

Eight layers, four experts per layer, top two active. Only the 24 expert tensors differ between Q4_K and TQ1_0. Both files retained all tensor names and dimensions and all 59 non-expert tensors were verified byte-identical to the F16 fixture, including routers. Both ran prompt and decode benchmarks in stock llama.cpp.

| Expert quant | Whole GGUF MiB | pp512 tok/s | tg128 tok/s |
|---|---:|---:|---:|
| Q4_K | 218.22 | 344.3 ± 3.8 | 55.6 ± 2.8 |
| TQ1_0 | 116.97 | 277.9 ± 3.2 | 69.6 ± 2.8 |

TQ1_0 was 46.4% smaller overall, ~19% slower on prompt processing, and ~25% faster on decode in this run. Expert block payload alone fell by 62.5% (4.5 to 1.6875 bits/weight). The F16 fixture was 632.22 MiB. Whole-file savings depend on the share of weights in expert tensors. See the adjacent CSV files for raw counters and the separate dense runs.

## Reproduce

Install NumPy 2.4.6 and gguf 0.19.0, and build llama-bench and llama-quantize from the revision above. Set `BIN` to the absolute path to the resulting binary directory. Run from the repository root:

```sh
work=$(mktemp -d)
python experiments/probe_bitnet.py
python experiments/make_fixture.py --moe f16 "$work/moe-f16.gguf"
python experiments/make_fixture.py --moe tq1 "$work/moe-tq1.gguf"
"$BIN/llama-quantize" --pure "$work/moe-f16.gguf" "$work/all-q4k.gguf" Q4_K_M 4
python experiments/make_fixture.py --moe f16 --q4-experts-from "$work/all-q4k.gguf" "$work/moe-expert-q4k.gguf"
"$BIN/llama-bench" -m "$work/moe-expert-q4k.gguf,$work/moe-tq1.gguf" -ngl 0 -t 4 -p 512 -n 128 -r 3 -o csv
```

For the dense comparison omit `--moe` and run stock `llama-quantize` independently for Q4_0, Q4_K_M, IQ4_XS and TQ1_0.

The archive probe showed that stock TQ2_0 decoding returned zeros for the archive's custom payload, while the archive's own decoder recovered all 1,536 ternary values. The archive's TQ1 encoder recovered those values after a manual reshape, but emitted a flattened matrix instead of preserving the expert axis. Its router matcher also did not recognize `blk.0.ffn_gate_inp.weight`. The working TQ1 benchmark uses **stock encoding with expert dimensions intact**, not the archived converter.

The linked Drive folder and `modws` were inventoried. The latter contains raw chunks of dense Qwen3.5 Q8_0 (10 parts) and Ternary-Bonsai PTQ1_0 (7 parts), not chunks of the two parent-folder MoE files. Direct Drive HTTPS downloads were unavailable from the benchmark workspace; these files were not run.

## Convert a local MoE model

The standalone converter replaces the archive's problematic path for supported standard GGUF models. It requires an unsplit little-endian input and recognizes routed `blk.N.ffn_{gate,up,down,gate_up}_exps.weight` tensors. It validates 3-D shapes and block alignment and does not modify router/shared weights. Prefer F16/BF16 weights. For an existing Q4 file, opt in explicitly and treat the result as a requantization experiment:

```sh
python tools/moe_tq1.py --allow-requantize Tiny-Moe.Q4_K_M.gguf Tiny-Moe.experts-tq1.gguf
python -m unittest experiments.test_moe_tq1
```

The standalone converter produced a 122,655,584-byte file from the 662,934,336-byte F16 synthetic MoE; all 24 experts retained their dimensions and all 59 non-expert tensors were byte-identical. The earlier llama.cpp benchmark measures the equivalent fixture-generated layout; it was not rerun on the standalone converter output. Verify inference and held-out quality with the target runtime before relying on a real-model conversion.

## Drive model: Tiny-Moe

Downloaded `Tiny-Moe.Q4_K_M.gguf` via the Drive connector and ran the standalone converter with `--allow-requantize`. The GGUF identifies itself as `Tiny_Test` (Llama, two experts, both active). The original was 90,008,224 bytes; the result was 45,329,024 bytes (49.6% smaller). All 123 names and shapes matched; 30 Q4_K and six Q6_K expert tensors became TQ1_0 and the other 87 tensors matched byte-for-byte.

Stock llama.cpp `efa8709c5421c9c9303aeab8e3a30efa5534c118`, CPU, four threads, three repetitions (`-ngl 0 -t 4 -p 256 -n 64 -r 3`):

| File | pp256 tok/s | tg64 tok/s |
|---|---:|---:|
| Original | 419.4 ± 4.8 | 54.9 ± 2.7 |
| Experts TQ1_0 | 290.9 ± 5.8 | 53.4 ± 2.6 |

Both files loaded and generated tokens. In three greedy continuation smoke tests (fox story, blue sky, apple on a table), the original tended to produce readable prose despite repetition and stray characters. The TQ1_0 file repeatedly emitted punctuation and fragmented words, e.g. `,,, a cl'''''''' in.` after `The sky is blue because`. This is a qualitative failure for this Q4/Q6-to-ternary recipe, not a held-out evaluation or evidence about ternary-aware training. The decode difference was smaller than run-to-run variation. Raw numbers: `tiny-moe-cpu.csv`. No AMD GPU was available.

## Router trace and expert-cache replay

The CPU tracer records actual `ffn_moe_topk` values during single-sequence, single-token evaluation. It includes the prompt tokens followed by greedy generation; it does not override routing. Callback synchronization makes it unsuitable as a timing benchmark. Tested with the same llama.cpp revision as the Drive Tiny-Moe run above. Build against its shared libraries:

```sh
L=/absolute/path/to/llama.cpp
B="$L/build/bin"
c++ -std=c++17 -I"$L/include" -I"$L/ggml/include" tools/trace_experts.cpp \
    -L"$B" -Wl,-rpath,"$B" -lllama -lggml-base -o /tmp/trace_experts
/tmp/trace_experts Tiny-Moe.Q4_K_M.gguf 'Once upon a time' 16 > trace.jsonl
python tools/replay_experts.py trace.jsonl --cache-bytes 8000000 \
    --expert-bytes 3000000 --link-gbps 12 --gap-us 100
python -m unittest experiments.test_replay_experts
```

The replay uses a cold LRU, one serial non-preemptive transfer queue, uniform expert sizes and a fixed inter-layer compute gap. It models serial expert accesses, not kernel scheduling or simultaneous pinning of a layer's experts. After each layer, both prefetch policies may enqueue experts for the next layer access: `previous` uses the last observed choices at that layer; `oracle` sees the upcoming choices. Both share the same cache and link limits. The oracle is perfect information at that horizon, not an optimal scheduler. Unused prefetch bytes count speculative transfers scheduled but not used before eviction or trace end, including still-in-flight work. Modeled elapsed time excludes trailing speculative work. Neither HIP nor Vulkan was timed.

The checked-in `tiny-moe-router.jsonl` contains 288 layer accesses across 24 token positions. Both experts were selected at every access. At the illustrative settings above, transfer stalls were 144.0 ms with no prefetch, 116.4 ms with previous choices and 115.3 ms with oracle. The ~1.1 ms oracle advantage is just the cold-start lookahead on this fully activated MoE, not evidence for a learned predictor. The modeled 3 MB slot approximates Tiny-Moe's 2.65–3.06 MB per expert. Next, collect a trace from a genuinely sparse MoE and sweep cache capacity and lookahead assumptions before training a JEPA head.

## Tiny-LLM-Engine-x: GGUF and latent drafter feasibility test

Inspected Tiny-LLM-Engine-x at `13cef84b82e47d6c00b0459b0986d6960f575956`. Its runner currently expects Qwen3/Hugging Face-style models, and its `Speculator` expects draft logits and task/KV-cache semantics. This repo does not vendor or modify that engine. The experiment uses a separate llama.cpp GGUF target so it can test our existing Tiny-Moe without first porting the model or changing the engine's sampling behavior.

Using the same tracer build as above, run:

```sh
OPENBLAS_NUM_THREADS=1 python experiments/jepa_draft.py /tmp/trace_experts \
    Tiny-Moe.Q4_K_M.gguf experiments/jepa_prompts.json
python -m unittest experiments.test_jepa_draft
```

The tracer's `--latent` mode records the frozen target's final normalized state and greedy next token. For each draft horizon, a small ridge head predicts a future final state from the present state; the approximate dequantized GGUF output projection maps it to a token. Training and evaluation use separate prompt lists. Only the current state's features are available to the predictor. The first token comes free from the target and is shared by both methods. Exact greedy prefix matching on held-out target trajectories is an **offline acceptance proxy**; it does not run a live verifier, manipulate a KV cache, or measure throughput. The float readout matched the actual target argmax in 74/75 held-out states, which is why only actual target IDs are used as verification labels.

The three-token draft averaged **0.043 extra accepted tokens per window** (3 extra tokens across 69 overlapping windows), versus zero for repeating the already-known token. This is a small feasibility result, not evidence of a speedup. Before porting to the engine, compare with a token-supervised head and an n-gram baseline on a larger, disjoint trace corpus. If acceptance improves, start with a single-sequence greedy GGUF runner and batched target verification with rejected-suffix KV rollback; check complete output parity against greedy decoding before benchmarking. The existing probabilistic engine speculator is not a drop-in verifier for deterministic latent proposals.

### Set-valued span mode

`jepa_tree` collects three seeded rollouts per training prompt (temperature 0.8, top-k 20). For each held-out greedy window it retrieves similar training prefix states conditioned on the already-known first token. The token baseline votes on observed suffixes. The JEPA-style mode predicts a **set** of future state spans by clustering the retrieved suffix representations, then projects each cluster centroid into a branch. This is nonparametric latent prediction, not a trained JEPA neural network. Both policies use the same neighbors, depth, and unique-node cap. Windows with no matching training token abstain and remain in the denominator.

```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.jepa_tree /tmp/trace_experts \
    Tiny-Moe.Q4_K_M.gguf experiments/jepa_prompts.json
python -m unittest experiments.test_jepa_tree
```

Across 69 held-out Tiny-Moe windows (43 with candidates), the token tree matched 14 extra tokens with 155 proposed nodes and the latent tree matched 10 with 154 nodes. The latent tree produced multiple first branches in 30 windows, but diversity did not translate into a win over token retrieval. This is an offline match against recorded greedy output, not an implementation or timing of tree verification. See `jepa-tree-tiny-moe.json` for the raw summary.

### Raaga: span content and motion

The same `jepa_tree` command now also runs three observed-phrase rerankers. A VL-JEPA-inspired content feature pools the normalized future states; a V-JEPA-inspired temporal feature keeps the ordered changes from the current state through the span. The blend concatenates both at equal weight. These are analogies to the papers, not pretrained video/vision-language encoders. Each mode gets a real observed phrase representative, ranked by the mode's retrieval weight, and the remaining slots use the token baseline's ranking. Held-out future states are never used to rank candidates.

On the same 69 Tiny-Moe windows, the token baseline accepted 14 extra tokens, the centroid-decoding baseline 10, content-only 12, motion-only 14, and the blend 12. The three rerankers and token baseline each proposed 155 total nodes. Keeping real phrases improved over centroid decoding, but the blend did not beat token retrieval. Results are in `jepa-raaga-tiny-moe.json`; these overlapping windows are not independent samples, and there is no live throughput measurement.

### Token-vote and motion blend

On a new, larger prompt split (12 train prompts, 10 held-out prompts), keep token retrieval votes and multiply votes for motion representatives by 1.25. This lets motion change close decisions without replacing votes. Both the baseline and blend used 572 proposed nodes across 230 windows. Baseline matched 90 extra tokens; motion alone 82; the blended ranker 92. That is two additional matches, not evidence of a robust gain. The experiment blends drafter scores only; it does not modify or merge the target model. Reproduce with the set-valued span command above, substituting `experiments/jepa_prompts_extended.json`; the raw summary is `experiments/jepa-motion-extended.json`.

## Live CPU greedy verification and rollback

This tests a cheap suffix-copy drafter, **not** the offline motion predictor. Both paths run the original Tiny-Moe Q4_K_M target; the speculative path verifies up to three draft tokens in one target call, discards the rejected suffix from the KV cache, and uses the target correction. Each run compares exact generated token IDs and EOS status against target-only greedy decoding. Timer excludes loading and prompt prefill, and includes drafting, verification and rollback. A mismatch is a failed run, regardless of speed.

```sh
L=/absolute/path/to/llama.cpp
B="$L/build/bin"
c++ -std=c++17 -O2 -I"$L/include" -I"$L/ggml/include" tools/greedy_cpu.cpp \
    -L"$B" -Wl,-rpath,"$B" -lllama -o /tmp/greedy_cpu
python experiments/greedy_cpu_suite.py /tmp/greedy_cpu Tiny-Moe.Q4_K_M.gguf
```

On the Tiny-Moe test revision above, four CPU threads, four prompts, up to 64 tokens and three paired trials per prompt: batched verification passed on three prompts but diverged on the blue-sky prompt at zero-based token index 32. The suite stops repeating a prompt after its first mismatch. A kernel/batch-shape numerical difference is a hypothesis, not established root cause. Forcing single-token microbatches for both paths passed 12/12 trials, including rollback, but took 15.25 s vs 14.64 s aggregate decode time (about 4.2% longer), despite reducing target calls from 756 to 534. There was no EOS hit in these runs; EOS parity is checked but not exercised. Raw paired results: `greedy-cpu-tiny-moe.jsonl`. Neither tested mode clears both the correctness and speed gates.

## Live rāga phrase book and CPU parity audit

`--trie` turns accepted token history into an ordered continuation trie. `--raaga BOOK` also loads an offline phrase book: sampled hidden-state spans from frozen Tiny-Moe are clustered by ordered motion, and real representative phrases are indexed by their two- to four-token lead-in. A book continuation contributes one quarter of an online trie vote, or supplies a draft when no online vote exists. This is a JEPA-inspired distilled lookup, not a neural predictor at runtime. The actual verifier still receives exact tokens; rejected drafts never enter the online trie. Use the same GGUF/tokenizer to build and consume the book.

Build the tracer and CPU verifier as above, then:

```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.build_raaga_book /tmp/trace_experts \
    Tiny-Moe.Q4_K_M.gguf experiments/jepa_prompts_extended.json /tmp/raaga.book
python experiments/raaga_cpu_suite.py /tmp/greedy_cpu Tiny-Moe.Q4_K_M.gguf /tmp/raaga.book
/tmp/greedy_cpu Tiny-Moe.Q4_K_M.gguf 'The sky is blue because' 64 4 --audit
```

The 281-entry book was built from training prompts only. On two separate 48-token prompts, serial microbatch verification passed all 18 paired trials across suffix/trie/rāga. The book raised accepted drafts per run from 23 to 24 and 6 to 10, but also raised proposed drafts from 36 to 51 and 12 to 30. Its serial mode was about 0.69× and 0.67× baseline speed. Batched rāga matched on the sky prompt and ran about 1.27× target-only speed there, but failed parity on the turtle prompt. No variant passed both gates. Raw results: `raaga-live-cpu.jsonl`.

The suffix-copy audit reproduced the sky mismatch at token index 32 using a fresh context for each replay, with the same accepted prefix and no rollback: single-token calls selected token 626, the four-token batch selected 1081, matching the two live outputs. Batch shape alone is sufficient to reproduce this divergence. This does not identify the exact kernel or establish general parity for serial microbatches.

### Tāla: cyclic speculation caps

Inspired by the recurring *āvartan* in [Gupta's discussion of tāla](https://www.humanitiesjournals.net/archives/2025/vol7issue2/PartE/7-2-72-911.pdf), `--taala 0,1,1,2` gives each committed-token position a phase in a four-position cycle. The phase caps the number of speculative suffix tokens after the known target token; zero is a rest (target only). Rejected guesses do not advance the cycle. This is a compute schedule, not a musical meter or a constraint on target text. The gate changes neither the phrase book nor the verifier.

```sh
python experiments/raaga_cpu_suite.py /tmp/greedy_cpu Tiny-Moe.Q4_K_M.gguf /tmp/raaga.book \
    --taala 0,1,1,2
```

With batched verification the sky prompt proposed 27 vs 51 drafts and ran 1.32× vs 1.28× target-only. The turtle prompt proposed 13 vs 30, passed parity in all three gated trials (ungated failed), and ran 0.97× target-only. This reduces exposure to larger batch shapes, not a numerical fix. Single-token microbatch runs all passed parity but remained slower than target-only. Raw results: `taala-live-cpu.jsonl`.

## Rāga–Tāla Atlas pilot

Source: [Comparative test spec v0.2](../docs/Raga_Tala_Carnatic_Hindustani_Comparative_Test_Spec_v0.2.md). `atlas_router.py` implements an initial causal next-expert-set prediction benchmark, not the whole Atlas. C_RAGA encodes directed relative layer paths; H_RAGA encodes ordered recent expert motifs. C_TALA encodes three-position subdivisions in a 12-position cycle; H_TALA encodes four-position partitions and their return markers. These are toy feature definitions inspired by separate traditions, not implementations of their musical grammars. Matched and cross arms use the same categorical predictor and fall back to per-layer frequency. `topology` is a layer-conditioned frequency baseline, not a full static topology extractor. Flat phase controls whether a hierarchy adds anything beyond knowing the phase. Scores are exact unordered expert-set matches.

```sh
python -m unittest experiments.test_atlas_router
python -m experiments.atlas_router
python -m experiments.atlas_router --train experiments/tiny-moe-router.jsonl \
    --test experiments/atlas-tiny-moe-heldout.jsonl
```

In the planted three-position grouping control the generic history arm scored 89.6%, C_FULL and CROSS2 100%, and H_FULL 94.4%. Flat phase also scored 100%: the test demonstrates phase sensitivity, not a hierarchical or tradition-specific advantage. An offset of one reduced C_FULL to 55.6% while generic was unchanged. IID arms varied around 25% chance. The periodic control intentionally matches C_TALA's subdivisions and is not a fair ranking of traditions. In the separate Tiny-Moe continuations all arms scored 100% on 288 held-out events because both experts always ran. Tiny-Moe SHA-256: `c70f8bce32ee5fba3c78e176313579dc21f68ef5c4379929e06f521be9c70cb2`; CPU tracer build `efa8709c5421c9c9303aeab8e3a30efa5534c118`. The two story/continuation prompts are only a smoke test, not a sufficiently diverse held-out workload.

Before claiming a runtime win: split sparse-MoE traces by prompt family, use both counterbalanced cycle controls and fitted phase discovery, measure per-run uncertainty and instrumentation overhead, and replay predictions at equal budgets. Router probabilities, transfer timestamps, runtime intervention and the optional FFN graft are not implemented in this pilot.

### Sparse Atlas CPU suite

```sh
python experiments/make_fixture.py --compact --moe f16 /tmp/atlas-compact.gguf
python -m experiments.atlas_cpu_suite /tmp/trace_experts /tmp/atlas-compact.gguf \
    /tmp/atlas-traces > atlas-sparse-cpu.json
python -m unittest experiments.test_atlas_router experiments.test_replay_experts
```

The deterministic random-weight Llama fixture has four experts and activates two. Real llama.cpp CPU routing was captured on six narrative training prompts and four held-out arithmetic/code/query prompts (1,056 held-out events). It is not a trained sparse MoE evaluation. Phase search used only leave-one-training-run-out scores over periods 2–16 plus no phase, with a fixed two-point minimum margin. It selected 16 (37.6% training CV vs 33.4% without phase), but flat phase did not beat the layer-frequency baseline under the held-out shift. All phase-aware arms shared that same period. A control shuffled training labels within each layer to retain marginal frequencies but break order; generic accuracy dropped from 64.7% to 53.3%.

Exact held-out expert-set accuracy: previous token's same-layer route 73.3%, generic history 64.7%, layer frequency 40.6%, flat phase 39.5%, C_FULL 34.4%, H_FULL 40.3%, CROSS 33.3%, CROSS2 40.2%. At a modeled four-slot cache, 12 GB/s link, and 100 μs between accesses, total stall across the held-out runs was 138.4 ms without prefetch, 53.0 ms for previous route, 59.8 ms for generic, 82.4 ms for C_FULL, 78.3 ms for H_FULL, and 33.2 ms for oracle. At eight slots, plain caching beat the learned arms. These are simulations, not observed transfers or speedups. No intervention, FFN graft, or correctness claims on a trained sparse model were made. See `atlas-sparse-cpu.json` for per-run results and `atlas-sparse-traces/` for raw traces.

### Actual disk reads under an expert cache budget

This is a physical-I/O replay, not model inference or a trained-model result. The 632 MiB random-weight Llama fixture has eight layers, four experts per layer, and two active. The tracer ran CPU inference to collect the routes; the separate replay opens the original GGUF with Linux `O_DIRECT`, reads each selected expert's three contiguous projection slices with aligned `preadv`, and verifies the requested byte sequence across policies. Four 18 MiB expert slots cap managed resident/in-flight payload at 72 MiB; this is not process RSS and excludes alignment buffers, transient copies and the model's non-expert state. OS/device-level caching below the filesystem is not characterized.

```sh
python experiments/make_fixture.py --ascii-tokenizer --moe f16 /tmp/stream-moe.gguf
/tmp/trace_experts /tmp/stream-moe.gguf 'Once upon a time' 24 > /tmp/stream-full.jsonl
head -32 /tmp/stream-full.jsonl > /tmp/stream-prefix.jsonl
python -m experiments.stream_disk /tmp/stream-moe.gguf /tmp/stream-prefix.jsonl --slots 4 --trials 2
```

The longer 336-event replay exceeded the command timeout; the recorded run uses the first 32 layer events (four prompt token positions), two paired trials, a 100 µs requested inter-event gap, one I/O worker and one outstanding prefetch. CPU model computation is not overlapped: the gap is an artificial sleep. Demand-only read 1.209 GB per trial and took 5.28–6.29 s. Previous-route read 1.322 GB (+9.4%) and took 5.40–5.77 s; 18 of 24 prefetched expert entries were subsequently used. One pair improved and the other regressed; do not claim a speedup. All four ordered request digests matched. The Drive Qwen MoE is above the connector's per-file transfer limit and the accessible Drive split folder did not contain that MoE. No trained model or token-output parity was tested here.

### Falcon H1 donor check and trained-weight Tiny-Moe top-1 ablation

Downloaded and tested Drive's `Falcon-H1-Tiny-Coder-90M.Q4_K_M.gguf`. GGUF metadata and tensors show a dense Falcon-H1 attention/SSM hybrid, 24 layers, hidden width 512 and FFN width 768. Tiny-Moe is Llama with 12 layers, hidden width 768 and expert FFN width 2048. Direct weight blending or swapping would not preserve geometry or semantics, so none was done. H1 runs as a standalone CPU coder: it completed `def square(x)` with `return x * x` in a greedy smoke test. This is not a code benchmark.

```sh
python tools/moe_topk.py Tiny-Moe.Q4_K_M.gguf Tiny-Moe.top1.gguf --topk 1
llama-bench -m Falcon-H1-Tiny-Coder-90M.Q4_K_M.gguf,Tiny-Moe.Q4_K_M.gguf,Tiny-Moe.top1.gguf \
    -ngl 0 -t 4 -p 256 -n 64 -r 3 -o csv
/tmp/trace_experts Tiny-Moe.top1.gguf 'The sky is blue because' 24 > top1.jsonl
head -96 top1.jsonl > top1-prefix.jsonl
python -m experiments.stream_disk Tiny-Moe.top1.gguf top1-prefix.jsonl --slots 4 --trials 2
```

Only `llama.expert_used_count` changed. All 123 tensor names/types/shapes/payloads matched, and the two stored experts differed in all 36 expert tensors. The altered model used expert 0 for 144 and expert 1 for 240 of 384 recorded layer requests. On four CPU threads, top-1 vs top-2 measured 691.5 vs 297.7 pp256 tok/s and 63.0 vs 53.0 tg64 tok/s. Two greedy smoke continuations looked the same, but top-k changes model semantics and this does not establish parity or quality. H1 measured 389.4 pp256 and 33.6 tg64 independently. See `h1-topk-cpu.csv`.

Physical-I/O replay of the first 96 top-1 layer events used a four-slot 11.67 MiB managed payload bound, not total inference RAM. Demand-only read 275.4 MB per trial; previous-route read 361.9 MB and was slower in both paired trials. Digests matched across policies. Replay was separate from inference; no end-to-end disk-backed tok/s is claimed. See `tiny-moe-top1-disk.json` and `tiny-moe-top1-router.jsonl`.

### Cross-model speculative CPU test (no expert streaming)

Same suffix-copy drafter and exact greedy parity gate, 48 generated tokens, up to three proposed suffix tokens, four CPU threads, three paired trials per model/prompt. GPU offload and expert streaming were not used. Speed ratios are paired total baseline decode time divided by speculative decode time, excluding load and prefill.

| Target | Code | Repetition | Prose | Exact trial matches |
|---|---:|---:|---:|---:|
| Falcon H1 | 1.00× | 3.19× | 1.84× | 9/9 |
| Tiny-LLM Q4_K_M | 1.46× | 1.21× | 1.17× | 9/9 |
| Tiny-Moe top-1 | 1.02× | 1.72× | 0.97× | 9/9 |

Falcon H1's recurrent/SSM memory rejected partial sequence deletion. `--checkpoint` snapshots sequence state before speculative calls, restores it on rejection, and replays the accepted prefix. Copy and restore/replay time are included; code used about 60 MB cumulative checkpoint bytes and 13 replay calls per trial, while the repetition case accepted every proposal with no replay. This is an opt-in hybrid rollback strategy, not proof of universal backend parity; the earlier Tiny-Moe divergence still applies. Bitnet-SmolLM-135M Q8_0 did not load in stock llama.cpp: missing `blk.0.attn_norm.weight` under its declared Llama architecture. The dense Tiny-LLM and Bitnet-SmolLM files were downloaded from the parent Drive folder; the larger split models were not used.

```sh
# Rebuild tools/greedy_cpu.cpp as above, with the latest source.
python experiments/spec_model_matrix.py /tmp/greedy_cpu \
    checkpoint:falcon-h1=Falcon-H1-Tiny-Coder-90M.Q4_K_M.gguf \
    tiny-llm=Tiny-LLM.Q4_K_M.gguf tiny-moe-top1=Tiny-Moe.top1.gguf \
    bitnet-smollm=Bitnet-SmolLM-135M.Q8_0.gguf
```

Raw paired results: `spec-model-matrix.jsonl`. These short prompts are a smoke test, and the intentionally repetitive prompt is favorable to suffix copy.

### Drive split Qwen3.5 CPU test

Reassembled all ten numbered pieces of `Qwen3.5-0.8B-Q8_0.gguf` in `modws` (833,592,096 bytes; SHA-256 `37ae482d336108d23516fa35e8e0c4126688d81018b87178a18d752a1357814f`). This is the dense Qwen3.5 target, not the separate Qwen2.5 MoE. Built llama.cpp CPU at `3a4d30417d94d6856b60ea3fcf9d4817dd512c58` and ran `python experiments/spec_model_matrix.py /tmp/greedy_cpu checkpoint:qwen35=/path/to/qwen.gguf`. All nine 48-token trials matched exact greedy IDs and stop status; none reached EOS. Code: 10.38 → 11.08 tok/s; repetitive: 11.14 → 27.26; prose: 11.06 → 19.66. Times include draft and checkpoint/replay costs, exclude prefill and model load. No draft GGUF, latent drafter, GPU, or expert streaming used. Favorable acceptance on these prompts is not a general guarantee. Raw results: `spec-qwen35-cpu.jsonl`.

### Drive ternary Bonsai and actual rāga drafter

Reassembled all seven `Ternary-Bonsai-2-2B-PTQ1_0.gguf` parts (429,183,456 bytes; SHA-256 `36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa`). Stock llama.cpp rejected tensor type 143. Built the PrismML-Eng/llama.cpp fork at `d22d403288e4fce2e8b3f344b98e5c8e71575d6e` and compiled the same checkpoint verifier and tracer against it. The fork loaded the file unmodified. No separate draft GGUF was loaded.

For each target, build a separate phrase book using the target's own tracer and `python -m experiments.build_raaga_book TRACER MODEL experiments/jepa_prompts.json BOOK --steps 20 --rollouts 2`. Run `python experiments/spec_model_matrix.py VERIFIER checkpoint:LABEL=MODEL` for suffix-copy, add `--trie` for the online trie, or `--raaga BOOK` for trie plus latent-motion book. Code, repetition and prose prompts use the same 48-token protocol above. Bonsai's book contained 64 entries; Qwen's 42. All applicable trials reproduced exact greedy IDs and stop status; none reached EOS.

Bonsai accepted per trial (code/repeat/prose): suffix copy 30/34/0; trie 30/34/0; trie plus rāga book 30/34/3. The three additional prose accepts cost three additional proposed tokens. End-to-end decode ratios vs target-only for Bonsai trie were 1.33×/1.44×/0.77×; with rāga book 1.34×/1.39×/0.76×. Separate timing passes can vary; no speed gain from the book was demonstrated. On Qwen the book kept the three acceptance counts unchanged (18/36/30) versus suffix copy and added three proposals on prose. Qwen's book comparison is against suffix copy, not an isolated plain-trie ablation. Raw results: `spec-bonsai-cpu.jsonl`, `spec-bonsai-trie-cpu.jsonl`, `spec-bonsai-raaga-cpu.jsonl`, and `spec-qwen35-raaga-cpu.jsonl`.

### Drive split Qwen3-0.6B MoE: speculation and cache prediction

Verified SHA-256 of each of the five raw chunks and the assembled 416,548,640-byte GGUF against the supplied manifest. Model SHA-256 `4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`; llama.cpp `0bc838c75ca2daedab8791077f954a0b8eff0c15`. It declares `qwen3moe`, 32 experts, top-16, and loaded in stock CPU llama.cpp. The speculation tests were resident-model greedy, four threads, 48 tokens, no drafter GGUF, no streaming.

```sh
python experiments/spec_model_matrix.py VERIFIER qwen3moe=MODEL
python experiments/spec_model_matrix.py VERIFIER qwen3moe=MODEL --trie
python -m experiments.atlas_cpu_suite TRACER MODEL /tmp/qwenmoe-traces \
    --gguf-sizes --slots 16 32 64 --steps 32
head -56 /tmp/qwenmoe-traces/test-0.jsonl > /tmp/qwenmoe-prefix.jsonl
python -m experiments.stream_disk MODEL /tmp/qwenmoe-prefix.jsonl --slots 32 --trials 2
```

Suffix/trie repeated code passed 3/3 exact trials each with speed ratios 1.61×/1.77× on code and 2.35×/2.19× on repetitive text. Both ordinary batched paths diverged at index 6 on prose; a fresh single-position audit gave 504 in both clean contexts while the live speculative path chose 1865. Unlike the earlier Tiny-Moe audit, the audited one-token call does not by itself explain this discrepancy. Serial microbatches passed 3/3 at about 0.77×. Checkpoint restore/replay (with audit collection on) also passed 3/3 at about 0.86× and accepted zero drafts. These are prompt-specific results, not a universal verifier guarantee.

Atlas held-out split: four full arithmetic/code/query traces (4,592 layer events), six narrative training runs. Previous-route recall was 76.8% (78.7% precision); generic history 61.2%, C_FULL 61.1%, H_FULL 60.9%, best traditional-only arm H_TALA 63.7%. Exact set scores were all under 1.5%, so overlap is the useful metric for top-16 prefetch. With actual per-expert GGUF slice sizes and a 32-slot-equivalent (6,881,280-byte) cache, modeled stalls were 1,204 ms demand-only, 1,006 ms previous-route, 1,209 ms generic, 1,210 ms C_FULL, 1,212 ms H_FULL, and 745 ms oracle. Previous-route scheduled about 3.0 GB of unused payload over those traces. The model uses a 12 GB/s link and 100 µs inter-layer gap; these figures are not measured inference. The separate direct-I/O replay of 56 events at the same managed budget read 187.2 MB demand-only vs 189.7 MB with one-ahead previous-route prefetch. It won one timing pair and lost the other; all four request digests matched. No live disk-backed inference or total RAM savings are claimed. Saved outputs: `spec-qwen3moe-*`, `atlas-qwen3moe-*`, `qwen3moe-disk-*`.
