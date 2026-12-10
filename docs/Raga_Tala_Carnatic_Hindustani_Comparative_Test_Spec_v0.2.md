# Raga–Tala Atlas: Carnatic × Hindustani Comparative Test Specification

**Version:** 0.2
**Status:** Research/test plan. No model-runtime result is claimed.
**Core differentiator:** Compare the *distinct organisational grammars* of Carnatic and Hindustani music across both melody (raga) and rhythm (tala), then test whether their different formal representations provide different computational affordances for analysing model/runtime behaviour.

## 1. Thesis and scope

The project is not merely “Raga = static structure, Tala = time.” Both traditions have melodic grammar, rhythmic grammar, improvisational practice, cyclic organisation, and performance-dependent variation.

The four-way comparison is:

1. **Carnatic Raga grammar**
2. **Hindustani Raga grammar**
3. **Carnatic Tala grammar**
4. **Hindustani Tala grammar**

The model atlas uses these as *inspiration for competing data representations and analysis algorithms*. A model's layer/expert topology is not literally a raga, and a token trace is not literally a tala. The research question is whether distinct formal encodings inspired by these traditions capture different aspects of model structure and execution.

## 2. Musical distinctions to preserve

The comparison must preserve differences without turning broad tendencies into absolute rules.

### 2.1 Raga: Carnatic and Hindustani

| Dimension | Carnatic-oriented representation | Hindustani-oriented representation |
|---|---|---|
| Classification lens | Melakarta parent-raga framework; 72 parent scales under the standard scheme; janya ragas can have asymmetric, vakra, or additional-note behaviour | Thaat classification commonly uses 10 parent scale families; a thaat is a classification frame, not itself a complete description of each raga |
| Scale/path representation | Explicit arohana and avarohana sequences; encode ordered, non-monotonic/vakra paths and permitted phrase patterns | Encode raga-specific ascent/descent, characteristic phrases (pakad), note hierarchy and phrase grammar; do not reduce a raga to its thaat |
| Ornament/intonation | Capture raga-specific gamaka types and their note-dependent execution, not merely pitch labels | Capture meend, andolan, kan, murki, taan and other raga/style-dependent ornaments as trajectories or phrase events |
| Improvisational organisation | Alapana, neraval, kalpana swara, RTP and composition-bound forms as distinct contexts | Alap, jor/jhala where applicable, vilambit/drut development, bol/taan/sargam and composition-bound forms as distinct contexts |
| Temporal/mood context | No simplistic claim that time-of-day assignment is absent in every Carnatic practice | Time/rasa associations are relevant in many Hindustani presentations, but encode as metadata or hypotheses, not universal law |

**Representation requirement:** For either system, the atomic object is not just a pitch set. It includes ordered movement, characteristic phrases, ornamentation, note emphasis, context and performance variation.

### 2.2 Tala: Carnatic and Hindustani

| Dimension | Carnatic-oriented representation | Hindustani-oriented representation |
|---|---|---|
| Cycle construction | Suladi Sapta Tala: seven tala families combined with five laghu jatis; anga sequence and variable laghu length are explicit | Tala represented by matra count, vibhag structure, tali/khali pattern, sam and characteristic theka |
| Beat subdivision | Gati/nadai (commonly tisra, chatusra, khanda, misra, sankeerna) is an explicit parameter; separate tala-cycle structure from subdivision | Layakari and subdivision/density are explicit performance variables; do not confuse a subdivision with changing the underlying tala |
| Rhythmic identity | Kriya/hand-counting and anga structure; mora/korvai/teermanam and yati-like constructions where relevant | Theka/bol pattern, sam-directed phrasing, tihai and layakari as phrase and cycle-level structures |
| Variation | Gati/nadai changes, korvai construction, mathematical phrase patterns and performance-specific variations | Theka variations, bol-bant, layakari, tihai and phrase development within the tala |
| Canonical pattern | Do not assume one fixed drum pattern defines every Carnatic tala | Theka is a major identity-bearing pattern in many Hindustani tala contexts, but performance and gharana variation must be retained |

Terminology and practice vary by repertoire, instrument, lineage and context. The schema must allow exceptions and multiple analyses.

## 3. The computational differentiator

Build **four feature encoders**, not one blended “Indian music” encoder:

- `C_RAGA`: Carnatic melodic grammar encoder
- `H_RAGA`: Hindustani melodic grammar encoder
- `C_TALA`: Carnatic rhythmic grammar encoder
- `H_TALA`: Hindustani rhythmic grammar encoder

Then compose tested feature sets:

- `C_FULL = C_RAGA + C_TALA`
- `H_FULL = H_RAGA + H_TALA`
- `CROSS = C_RAGA + H_TALA`
- `CROSS2 = H_RAGA + C_TALA`
- `GENERIC = tradition-neutral topology + event-sequence baseline`

Cross combinations are ablation controls, not claims of authentic musical fusion.

### Candidate representation mapping to model runtime

| Musical formalism | Candidate model/runtime representation to test |
|---|---|
| Melakarta generative combinatorics | Enumerated legal static topology/configuration space |
| Thaat as classification frame | Coarse structural family/classifier; must not be mistaken for complete behavioural identity |
| Arohana/avarohana | Directed, ordered layer/expert transition path; preserve reverse/asymmetric paths |
| Vakra path / characteristic phrase | Non-monotonic or motif-specific activation route |
| Gamaka / meend / andolan | Continuous activation/router probability trajectory rather than discrete state alone |
| Pakad / phrase identity | Short discriminative runtime motif or expert-transition signature |
| Carnatic anga + jati | Hierarchical cycle: component sequence plus variable count/length parameter |
| Hindustani vibhag + tali/khali + sam | Cycle partition plus event accents, contrast markers and return anchor |
| Gati/nadai | Subdivision/density parameter over a fixed structural cycle |
| Theka / bol sequence | Canonical event signature attached to a cycle |
| Korvai / teermanam / yati | Constructed repeated or shaped event sequence with explicit closure rule |
| Tihai | Repeated phrase with a defined return/landing condition |
| Laya | Measured runtime rate and density, independent of structural representation |
| Integer radial KV policy (Schwarzschild-inspired) | Fixed-point EMA and distance tier over 32-token logical pages; compare against recency and equal-budget generic heavy hitters |
| C_TALA / H_TALA page actions | Asymmetric local windows vs bounded cycle anchors; derive phase from the corresponding labeled structure, with a flat-clock and shuffled-phase control |
| Raga-conditioned prefetch | Read-only C_RAGA/H_RAGA prediction driving bounded, best-effort cache hints, without changing attention or expert routing |

These mappings are hypotheses for feature engineering. Validate each mapping independently.

## 4. Research questions and hypotheses

**RQ1:** Which features of model topology are captured by the four encoders, and which are lost?

**RQ2:** Do Carnatic-inspired hierarchical parameterisations (e.g. explicit anga/jati/gati) better capture structured workload or scheduling patterns than a generic cycle representation?

**RQ3:** Do Hindustani-inspired phrase/theka/return-anchor features better predict repeated event sequences or expert routing?

**RQ4:** Does a system-specific melodic representation (ordered path + phrase + ornament trajectory) outperform pitch-set/graph-only features on non-linear runtime traces?

**RQ5:** Does the matched full representation (`C_FULL` or `H_FULL`) outperform cross-system and generic controls?

**H1:** Explicit hierarchical parameters improve representation of selected structured traces over a flat event sequence.

**H2:** Phrase/anchor representations improve held-out prediction of recurring transitions when recurrence exists.

**H3:** Carnatic- and Hindustani-inspired encoders exhibit different strengths across workload classes; neither is presumed universally superior.

**H4:** The combined representation improves a pre-registered runtime prediction or intervention metric over static-only and trace-only baselines.

## 5. Data model

### 5.1 Static model topology

Record:
- model file hash, architecture and GGUF metadata;
- layers/blocks, dimensions, attention/SSM/FFN types;
- expert count/top-k/router shapes;
- tensor shapes, types and quantisation;
- component and dependency graph;
- static layer/expert similarity.

Validate tensor semantics against the actual loader, not names alone.

### 5.2 Runtime event trace

Record causally ordered events with monotonic timestamps:
- request/run/model/runtime commit;
- token index and phase (prefill/decode);
- layer/block index;
- expert IDs and router probabilities;
- activation norms or selected projections;
- kernel start/end and dispatch duration;
- weight request/ready/resident events;
- bytes, cache state and dropped-event counters.

Do not store raw user prompts by default. Use controlled, synthetic or scrubbed workloads.

### 5.3 Encoded trace views

For each trace, derive and retain:
- raw ordered event sequence;
- directed transition graph;
- phrase/motif inventory;
- cycle/anchor candidates with confidence;
- hierarchical segmentation;
- continuous probability/activation curves;
- measured timing and event density.

Never discard raw events when deriving a musical-form-inspired view.

## 6. Test matrix

| Arm | Encoder | Test purpose |
|---|---|---|
| A | Generic topology | Static baseline |
| B | Generic event sequence | Temporal baseline |
| C | C_RAGA | Carnatic melodic grammar alone |
| D | H_RAGA | Hindustani melodic grammar alone |
| E | C_TALA | Carnatic rhythmic grammar alone |
| F | H_TALA | Hindustani rhythmic grammar alone |
| G | C_FULL | Matched Carnatic-inspired combined view |
| H | H_FULL | Matched Hindustani-inspired combined view |
| I | CROSS / CROSS2 | Detect whether matching matters |
| J | Static + temporal, no tradition-specific grammar | Generic combined baseline |
| K | Shuffled order | Sequence negative control |
| L | Phase/anchor randomisation | Cycle negative control |
| M | Synthetic cycles | False-positive control |
| N | Instrumented, action disabled | Observer-overhead control |
| O | Predictor-driven action | Actual runtime benefit |

Same model, quantisation, runtime, hardware, prompts, decoding parameters and instrumentation budget across comparable arms.

### KV and prefetch action controls

Split Arm O into O-P (prefetch only, exact-output gate) and O-K (KV residency/precision/mask intervention, approximate). O-P compares against demand-only, previous-route, and generic prediction under equal bytes, lead time and concurrency; log useful and wasted bytes, decode time and greedy IDs/stops. O-K compares against native slot reuse, recency/sliding-window and generic heavy hitters, under equal actual resident bytes and equal recent protection; record KV precision, retained attention mass, conversion/movement cost, long-context retrieval, CE/perplexity, and output drift. Include N with score collection enabled but action disabled. Compare tradition-specific features against flat phase, shuffled anchors, and cross-tradition controls. No musical benefit follows from a planted periodic trace.

32 tokens define a logical page, not a GGUF quantization block: quantization block alignment applies to the kernel's packed element axis. Software pins residency, not L2 placement. Use a bounded anchor count; no key-only tier for unmodified attention (values are required), and do not evict without an explicit miss policy. The unsigned radius rule is shifts/adds, not CLZ or log-linear; EMA/bonuses and observer costs are real. Sparse masking must skip work in the actual kernel to save dot products. Keep absolute positions and RoPE unchanged. Requantization and masking may change perplexity and greedy output. Native llama.cpp slot reuse is the runtime baseline, not a shifting array.

## 7. Primary test: held-out next-event / next-expert prediction

Task: predict next expert set, next block/event, or next weight request using only information available before the target.

Baselines:
- most frequent event;
- static topology;
- recent-history Markov;
- generic topology + history;
- each of the four tradition-inspired encoders;
- matched full and cross-system combinations.

Metrics:
- top-1/top-k accuracy;
- per-class precision/recall;
- probability calibration / log loss;
- prediction lead time;
- false and missed prefetch;
- unused prefetched bytes;
- predictor latency and memory overhead.

Split by prompt family and full run, not adjacent tokens, to avoid leakage. No encoder may inspect future router outputs or target-event metadata.

**Decision:** A system-specific encoder earns support only if it beats the generic baseline and its matched/cross alternatives on the pre-registered held-out metric, with confidence intervals and bounded overhead. Otherwise report no demonstrated advantage.

## 8. Secondary test: motif, cycle and phrase discovery

1. Predefine event alphabet, sampling resolution and minimum motif support.
2. Fit motif/anchor discovery on training traces only.
3. Evaluate recurrence and phrase stability on held-out runs.
4. Compare with shuffled, phase-randomised and synthetic-periodic controls.
5. Report support, recurrence interval, confidence, false-discovery correction and workload dependence.

Do not force a fixed cycle. If traces are non-periodic, retain phrase/path analysis and state that cycle detection failed or was inapplicable.

## 9. Runtime intervention

Only proceed if prediction has demonstrated held-out value.

Possible intervention:
- expert-weight prefetch;
- anticipated block buffer preparation;
- queue prioritisation;
- bounded scheduling hint.

Randomised paired conditions:
1. baseline action;
2. predictor active but ignored;
3. predictor-driven action;
4. sham predictor with matched overhead.

Measure end-to-end latency, throughput, p50/p95/p99, memory, wasted prefetch, correctness and fallback behaviour.

Success requires a pre-registered practical improvement, no correctness regression, and acceptable tail latency/memory. Prediction accuracy alone is not runtime benefit.

## 10. Optional dense-to-MoE graft test

Keep the Tiny-MoE + SmolLM FFN graft as a separate experiment, not as proof of the cultural-grammar hypothesis.

Candidate facts from prior GGUF inspection:
- both hidden width 768;
- Tiny-MoE FFN intermediate 2048, SmolLM dense donor intermediate 1024;
- donor 6 blocks, base 12 blocks.

Proposed mapping: donor `j=floor(i/2)` to base block `i`. Preserve base embeddings, tokenizer, attention, router, experts, output head and quantised tensors. Add donor FFN as a separate residual branch:

`h_new = h_base + alpha * h_donor`

Alpha sweep: `0, 0.025, 0.05, 0.10, 0.20`.

Fail closed on tensor, activation, normalisation or layout mismatch. Alpha zero must reproduce the base control path. Shape compatibility does not establish semantic compatibility. Evaluate held-out loss/quality, repetition, latency and numerical parity; no gain is assumed.

## 11. Reproducibility and integrity

Record:
- source commit and patch hash;
- model hashes;
- compiler, backend, driver and device;
- exact test command/config;
- raw traces and per-run outputs;
- random seeds;
- instrumentation overhead;
- failed runs and fallbacks;
- all pre-registered metrics and exclusions.

Do not alter quantisation or baseline numerical path to manufacture a result. Do not treat duplicated synthetic experts as evidence of learned diversity. Report only tests that actually executed.

## 12. Milestones

- **M0:** validated GGUF/static topology extractor.
- **M1:** trace schema and low-overhead runtime capture.
- **M2:** four separate encoders with unit tests and synthetic fixtures.
- **M3:** interactive atlas showing topology, melodic-path view, rhythmic-cycle/phrase view and timeline.
- **M4:** held-out prediction benchmark and ablations.
- **M5:** controlled runtime intervention.
- **M6:** optional FFN graft and alpha sweep.
- **M7:** reproducibility package and final report.

## 13. Source notes

1. Karthik S. Vedula, *The Algorithm Behind Ragas in Carnatic Music*, Raga Interactive. https://karthikvedula.com/posts/raga-interactive/
   Supports the Carnatic swara inventory, arohana/avarohana, vakra examples, Melakarta construction and the warning that scale alone is not the whole raga.

2. *Music and Mathematics: Exploring Rhythmic Structures in Indian Tala System*, supplied PDF, 2025. https://www.humanitiesjournals.net/archives/2025/vol7issue2/PartE/7-2-72-911.pdf
   Use the paper as the user's requested source; verify full text before publication. Direct PDF retrieval was unavailable during spec generation.

3. *Indian Art Music: A Computational Perspective*, computational-musicology chapter. https://repositori-api.upf.edu/api/core/bitstreams/04a29479-fb44-4805-967d-f4808b79518c/content
   Supports tala-cycle structure, hierarchical metrical events, Hindustani theka and the comparatively less fixed canonical rhythmic patterns in Carnatic contexts.

4. Bonnie C. Wade, *Music in India: The Classical Traditions*, chapter on meter/rhythm (source scan). https://static1.squarespace.com/static/61509123dbba3159acb3709f/t/615093380580ec0880020f3a/1360833192493/Wade1979-MusIndiaCh5MeterCh6RhythmInstr.pdf
   Supports distinctions between Carnatic anga/laghu structure and Hindustani vibhag/tali/khali organisation.

5. *Sangita Natya: Tala, Rhythm and Metre* (open scholarly teaching resource). https://pustakalaya-org.github.io/vol09_sangita_natya/chapter05_tala.html
   Describes Suladi Sapta Tala, jati/gati and Hindustani tala via matra, vibhag, tali/khali, sam and theka.

6. *Comparison of Raga in Hindustani and Carnatic Music* (institutional research document). https://spmvv.ac.in/ddefiles/ugcproposals/2025/05/MAMUD4_1_Research_and_Contemporary_Music_Musicologists.pdf
   Supplementary comparison. Treat broad generalisations as tendencies and cross-check against specialist sources.

**Publication caveat:** The project must have a musicologist or trained practitioner review the taxonomy and encodings. Traditions are internally diverse; no single table should be treated as exhaustive or universally normative.
