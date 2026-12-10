# Model-free speculative drafter — spec sheet

**Revision:** 0.1 · **Status:** CPU reference prototype; proposed port contract for [kindi-AMDx](https://github.com/Maxritz/kindi-AMDx) · **Default:** disabled. No changes made to kindi-AMDx.

## 1. Purpose and scope

Accelerate greedy generation when a single target model is repeating a token pattern. Propose from token history and optionally from a small token-ID phrase book; **no second GGUF, separate model, sampling change, or quantization change**. The target retains authority over output. This specification covers greedy decoding only; it does not establish parity for stochastic sampling or arbitrary GPU kernels.

## 2. Proposal and abstention

| Item | CPU reference behavior |
|---|---|
| History | Prompt token IDs plus committed generated IDs only. State is request-local; rejected draft tokens never enter the history or trie. |
| Suffix mode | Match the longest available suffix of 2–4 IDs to an earlier occurrence, newest first, then copy its observed continuation. |
| Trie mode | Index observed continuations under all 2–4 token context keys. Search longest key first. Traverse by highest child visit count, with lowest token ID breaking ties. Index only complete observed paths of the configured depth. |
| Verification block | `B` includes one committed input plus up to `B−1` proposals. Reference range 2–32; first experiment uses `B=8`. Bound proposal length by remaining generation/context budget. Truncate before EOG. |
| Abstention option | Candidate tested: minimum 4-token key, one eligible continuation at each retained step, at least two usable draft tokens, and an eight-token cooldown after a rejected block. Implement the minimum after any EOG/budget trimming in the port; the reference checks the minimum before EOG trimming. Abstention is not a parity guarantee. |
| Optional phrase book | `n key_ids... m continuation_ids...`, one entry per line; `2 ≤ n ≤ 4`, `1 ≤ m ≤ 31`. Use observed votes first (weight 4 per visit; optional book adds weight 1 per distinct candidate at each prefix). For a port, require tokenizer identity/hash and vocabulary range checks. Exclude from the initial baseline. |
| Optional pacing | A cyclic list of maximum proposal lengths, including zero to skip. Index by committed output position. Advisory only; does not alter KV precision, cache residency, or attention. Exclude from the initial baseline. |

Use a bounded index or reset on context/session changes in a production port. The reference does not impose a separate memory cap beyond the test context. Do not share private prompt history or proposal state across requests.

## 3. Target integration contract

1. Prefill once. Take the next deterministic target argmax and stop if it is EOG. Verify against the same model, tokenizer, KV type, position IDs, causal mask, and tie-breaking as target-only decode.
2. Commit the target token. If the proposer abstains, decode it as a single-token step. Otherwise, run it and its draft suffix at consecutive positions; request a logit row for every verified input. Compare each proposal to the **preceding input position's** greedy prediction.
3. Commit only the longest matching prefix. On rejection, discard rejected tokens and all later tentative state. For a backend with complete rollback, retain the accepted prefix; otherwise checkpoint the relevant sequence state **before** the block, restore, and replay the committed tokens. Verify restored state covers KV, positional bookkeeping, and recurrent state where applicable. If restoration is unsupported or fails, treat that run/configuration as failed; never continue with potentially stale state.
4. Use the target's continuation after the accepted prefix. Do not emit or stream tentative tokens. Stop exactly where the target-only run would stop.

**Known numerical limitation:** batched target logits can differ from single-token logits, even without rejection. Confidence, checkpointing, and a successful rollback do not prove the batched run is exact. Test single-step verification as a diagnostic; it can remove the throughput gain. Keep target-only as the default. If exact output is a hard product requirement for arbitrary prompts, use target-only unless the backend provides a verified equivalence contract; finite benchmark parity alone isn't proof.

## 4. kindi-AMDx experiment matrix

For each model, pin the GGUF hash, tokenizer, backend/build, device, weight quantization, KV format, context, sampling and thread settings. Start with stock KV, unchanged weights, and no extra predictor. Run each backend (CPU, then supported AMD backend) as a separate matrix; don't transfer parity claims across CPU/GPU, dense/MoE, or hybrid recurrent variants.

| Arm | Configuration | Purpose |
|---|---|---|
| A | Target-only, single-token greedy | Exact reference and clock baseline |
| B | Always-draft suffix, block 8 | Minimal no-model proposer |
| C | Always-draft trie, block 8 | Incremental trie comparison |
| D | Abstaining trie, block 8 | Determine whether skipping low-confidence proposals pays off |
| E | Serial verifier / checkpoint-replay as applicable | Diagnose batch drift or rollback failures; report overhead separately |

Calibrate on disjoint prompts, then freeze settings for the holdout. Include code, prose, repetition, chat EOG, long prompt/near-capacity context, partial acceptance and full rejection. Ensure some EOG cases actually draft near the stop; an EOG run with zero proposals only tests ordinary stopping. Alternate paired run order, report at least three timing repeats, retain mismatches, and count unique prompts separately from repeats.

**Acceptance gates:** zero greedy ID or stop-position mismatches on the declared suite; no crash or stale state on rollback; measurable paired wall-time improvement on the intended workload without an unacceptable regression on the declared workload mix. Report prefill and generation separately, and their sum; include proposals, verification, rollback/replay and state-copy costs. Record output IDs or hashes, first divergence index, stop reason, generated count, proposed/accepted counts, abstentions, target calls, replays, checkpoint bytes, and peak RSS/VRAM where measurable. If an arm fails parity, its speed is diagnostic only.

## 5. Reference implementation and measured limits

- [`tools/greedy_cpu.cpp`](../tools/greedy_cpu.cpp): CPU reference. `greedy_cpu MODEL PROMPT 32 8 --trie`; add `TRIE_MIN_MATCH=4` for the gate, `C60_THREADS=2` for the tested thread count. `--serial-ubatch`, `--checkpoint`, and `--audit` are diagnostic options, not interchangeable correctness promises.
- [`experiments/run_trie_abstention.py`](../experiments/run_trie_abstention.py): calibration and eight-prompt holdout, using Qwen3 MoE Q4_K_M and llama.cpp `0bc838c75ca2daedab8791077f954a0b8eff0c15`.
- On that suite, always-draft trie matched **5/8** prompts at **1.17×** aggregate; abstaining trie matched **7/8** at **1.19×**, and achieved **1.84–2.03×** on the two repetition prompts. Aggregate is geometric mean of first paired timings including prefill. One EOG prompt matched, with no draft proposals. Serial verification matched **8/8 paired runs across four follow-up prompts**, without a speed gain. No kindi-AMDx or AMD GPU measurements yet.
- [Fresh paired logs](../experiments/qwen-moe-trie-abstention.jsonl) · [Serial follow-up](../experiments/qwen-moe-trie-abstention-serial.jsonl).
