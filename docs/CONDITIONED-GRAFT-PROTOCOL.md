# Conditioned FFN graft evaluation protocol

This is a proposed protocol, not a completed training run. Keep the Tiny-Moe/SmolLM graft separate from Qwen speculation, streaming, and musical corpus evaluation. A graft changes target logits and adds donor compute; an exact speculative proposer does neither.

## Preflight and calibration

1. Recover the reference code, exact donor checkpoint (or matching tensor hashes), token fixtures, and reference logits. The current Drive donor and the submitted donor have different file hashes. Freeze base and donor and compare the ungrafted reference with stock llama.cpp on the same token IDs. A native alpha-zero path must avoid executing the donor branch and match the original greedy tokens and stops.
2. Separate **fit**, **validation**, and untouched **test** by document/source family. Fit parameters on the fit split, select hyperparameters and mappings on validation, score the locked test once. The calibration split used to train gates is not held out from gate training. Target 1,000+ independent test sequences, report both token-weighted CE and document-level paired intervals, and retain a longer-context stratum. Run multiple seeds and report per-seed outcomes.
3. Define the baseline residual output `h` and donor input precisely at each layer. Form a normalized donor contribution `d = donor / max(RMS(donor), eps) * RMS(h)` with a bounded gain. Log zero-norm cases. Identity is obtained by a separate zero-gain arm, not a sigmoid initialized at zero logits (which would yield 0.5).

## Matched comparisons

| Arm | Residual branch | Trainable parameters |
| --- | --- | --- |
| Native baseline | None | None |
| Fixed alpha | Original frozen donor branch | None; alpha selected on validation |
| Per-layer gain | Same donor and normalization | One scalar per grafted layer |
| Conditioned gate | Same donor, bounded gain times sigmoid over current base activations | Start with one scalar output per layer (width + bias), then low-rank channel gates only if needed |
| Gate-input control | Identical frozen donor and gate parameter count; input is a shuffled-within-fit or fixed non-informative feature | Same as conditioned gate |
| Donor control | Same projection sizes/MACs, normalization and gate; frozen matched random donor | Same as conditioned gate |

Test normalization on/off at a fixed mapping before selecting more layers. A dense per-channel `W` is not a cheap gate: at width 768 across 12 layers it is about 7.1M weights before biases. The scalar-conditioned arm isolates useful input dependence at much lower cost. If training with teacher-forced CE, gradients must pass through the downstream frozen model; cached donor activations alone are insufficient because earlier grafts change downstream inputs.

Mapping comparisons need explicitly different definitions: the current `floor(i/2)` repeated mapping already approximates relative depth for 12:6. Use one-to-one on a declared six-layer band, centered relative-depth nearest neighbor (predeclare tie rules), sparse validation-selected placement, and a layer-count/compute-matched control. Reject duplicate mappings and report active donor branch count. An unconditionally evaluated sigmoid gate does **not** save donor compute; test any hard skip separately and include its quality and latency.

## Instrumentation and decisions

Collect per-layer base/donor RMS, branch cosine, residual RMS change, gate distribution, gate gradient norms, expert-routing entropy and route churn, per-token loss, and CPU wall time/peak RSS. Use warm and cold conditions where relevant. Claim benefit only if the paired holdout improvement is meaningful and reproducible and the extra native inference cost is acceptable. Until then do not alter the CPU speculative verifier or the target GGUF.

Evaluate Carnatic and Hindustani features on labeled musical workloads as a separate study. Retain lineage-specific labels and annotate phrase boundaries and timing independently. Compare generic temporal features, each tradition's own features, matched and cross combinations, and parameter-matched shuffled-feature controls. Do not use ordinary text router traces as evidence of music classification or confuse a fixed clock with a learned tāla.

## Completed CPU pilot

Frozen Tiny-Moe Q4_K_M and Drive Bitnet-SmolLM-135M Q3_K_M, dequantized to FP32 for a JAX CPU forward/backward pass. Repeated mapping `i//2` only. Each learned run used 24 Adam updates with two 24-token sequences per update. Fit/validation/test: 96/24/96 windows across 4/2/4 disjoint documents. Validation shares two authors with fit; test shares none. Lower cross-entropy is better (nats/token).

| Arm | Validation | Test |
|---|---:|---:|
| Ungrafted | 6.65122 | 7.62846 |
| Raw fixed .025 (best nonzero fixed on validation) | 6.66003 | 7.63047 |
| Raw fixed .05 (original control) | 6.66798 | 7.63365 |
| Normalized fixed .025 | 6.71060 | 7.63922 |
| Normalized fixed .05 | 6.74654 | 7.63278 |
| Per-layer, seed 42 / 43 | 6.69741 / 6.70238 | 7.62563 / 7.61570 |
| Conditioned, seed 42 / 43 | 6.57610 / **6.54481** | 7.52904 / **7.42778** |
| IID noise, seed 42 / 43 | 6.69264 / 6.70167 | 7.62493 / 7.61523 |

By validation CE, pick seed 43 for conditioned and seed 42 for both per-layer and noise. Both conditioned seeds beat the ungrafted baseline and their same-seed noise controls on test. The validation-best conditioned gate improved test CE by 0.20068 nats/token; its four document-level deltas were −0.16527, −0.22057, −0.19870, and −0.21817. Conditioned and IID-noise arms each trained 9,228 scalar parameters, vs 12 for per-layer. The raw fixed arms beat neither the ungrafted baseline nor the conditioned gate on validation. Four test documents do not establish broad generalization.

Alpha zero reproduced the ungrafted JAX logits exactly. Ungrafted JAX vs stock llama.cpp (`0bc838c75ca2daedab8791077f954a0b8eff0c15`) matched argmax at 23/24 positions, with mean/max absolute logit errors 0.118/1.019. This is not native graft validation or a latency benchmark. The donor hash differs from the supplied run report. No musical data or long-context tests were run; the original GGUF was not modified.

Artifacts: [scores, hashes, and layer measurements](../experiments/conditioned-graft-cpu.json), [gate checkpoints](../experiments/conditioned-graft-cpu.npz), [CPU trainer](../experiments/train_conditioned_graft.py), and [llama.cpp oracle](../tools/graft_reference.cpp). Re-run with JAX CPU 0.5.3 and GGUF 0.19.0: `python -m experiments.train_conditioned_graft BASE.gguf DONOR.gguf gutenberg.zip ORACLE results.json --steps 24 --test-per-doc 24`. The corpus archive is the NLTK Gutenberg ZIP (blob `f99e4d857456daefc5ae075d10bdde5f57083a9c`).
