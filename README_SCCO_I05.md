# Ziwago SCCO I-05 — Information-Preserving Architecture

**Status: diagnostic release, not a production language switch.** I-04 failed to generalize synthetic agreement. I-05 uses the user-provided real BPE assets and a small document-disjoint corpus sample to locate the bottleneck. A fresh reduced CPU organism is used; no trained checkpoint is required or loaded. The controlling mesh and production decoder are unchanged. Only two existing source files change (BPE merge parsing); other code is additive. No original archive is modified.

## Corpus and BPE audit

The supplied `ziwago_parallel_research_corpus_only.zip` contains 9 entries: two tokenizer assets, seven JSONL corpora, 185,809 records total. Declared licenses are copied into `results/corpus_05.json` from archive metadata, not independently verified. 50,257 contiguous vocabulary IDs, 50,000 merge rules. The two original parsers ignored eight valid hash-prefixed merges (49992 accepted); now only `#version:` headers are skipped. All merge pairs in the supplied assets have valid vocabulary components and merged symbols (separate inspection). 24 sampled texts per corpus, 168/168 UTF-8 round trips under the existing `Flat.encode_text` normalization (strip, add leading space); not a proof of canonical GPT-2 tokenization parity. Corpus text and tokenizer files are not redistributed in the release; external asset hashes are validated. The token windows in the manifest retain only short BPE IDs, document hashes, source, class and offset.

## Main controlled protocol

- Select at most 1,000 unique documents per split from each of TinyStories and UD EWT, using SHA-256 of stripped text (test if first 32 bits modulo four are zero). Select six common alphabetic BPE tokens using only training counts across both sources: ` the`, ` of`, ` and`, ` to`, ` in`, ` that`. 48 training windows (8 per token, 4 per corpus), 36 test windows (6 per token, 3 per corpus), 84 distinct document hashes and unique ordered triples. Exact-document and exact-window disjointness, not semantic deduplication or an official held-out corpus split. These are familiar single BPE tokens in naturally occurring three-token contexts. Current-token recognition, NOT next-token prediction, grammar learning or language generation. Predecessor tokens precede the current token; only its four physical ticks are decoded. Natural context may correlate with target (prefix-only VSA control 25.93% vs chance 16.67%).
- Actual `CompositionalVSABPEEncoder` with full provided assets, n_base=2048; all six target IDs are in its base range, preceding tokens may be compositional. Normalized 64D vectors passed directly to actual `IntegratedOrganism.present` (3x64 CPU cortex, 4 ticks per token); not full `Flat._language_token_components`, temporal codec or dialogue. Three seeds (211,307,401), two modes (frozen host, host with native local plasticity and existing `SpikingLanguageLoop.learn` applied after the current token during pretraining). Two pretraining passes on the same 48 examples, 48 probe-fit examples on that training set with native host learning disabled, then 36 test examples with learning disabled. 2160 continuous ticks per run; 12,960 total. No state reset across phases. Native training includes 288 apical/mesh updates with nonzero reported mesh update norm and 1,152 credited ticks. This is supervised current-token recognition, not reward-only learning. More training or a trained full host may behave differently.
- Offline BSSC calibration uses only the first 1,152 (pretraining) ticks of each run, no token targets. `w_z = clip(1.08 * q80(1+.25 ADO) / max(q20(release_z),1e-6), 1.35, 3.0)`. Graph fixed before replay (retrospective use of pretraining observations, no claim of online causality during calibration). All execution uses actual recorded ATP/ADO, no host chemistry change. Diagonal graph 192 contacts aliases same port across zones. Compare old gain 1.35, calibrated gains, fixed maximum 3.0, selection of 64 distinct sources by training-only Bernoulli variance with round-robin zone quotas (64 edges), adaptive graph (52 base + 8 SEM I + 4 SEM II; predictive selection, 512 candidates; growth only during pretraining replay), and ablation masking SEM outputs. `max_gain` is a diagnostic control, not a proposed permanent gain.
- One independent `TemporalProbe` head per representation, existing 516D temporal feature extractor, 250 Adam steps, L2=.001; raw flattened four-tick linear heads also saved. No mixtures of logits. Direct normalized VSA and prefix VSA are controls, not bypasses in production. Independent training and replay leave exported host state unchanged (6/6). Full host learning happens only in the isolated trained experimental mode; no existing organism weights are overwritten.

### Main results (mean across three initializations; same small held-out corpus)

| Representation | Frozen host test | Native-learning host test |
|---|---:|---:|
| Direct current VSA | 100% | 100% |
| Prior two VSA vectors only | 25.93% | 25.93% |
| Original mesh | 8.33% | 12.96% |
| All zonal binary spikes | 15.74% | 12.04% |
| Fixed BSSC 1.35 | 16.67% | 16.67% |
| Calibrated BSSC | 15.74% | 16.67% |
| Maximum gain 3.0 | 15.74% | 20.37% |
| Selected sources | 16.67% | 16.67% |
| Adaptive SCCO | 15.74% | 16.67% |
| Adaptive without SEM outputs | 15.74% | 16.67% |

Chance 16.67%; do not infer statistically reliable superiority. Native mesh fits training (97.92%) but test 12.96%; independent probes do not establish all possible information content. Every adaptive graph acquires 8 first-level engrams; masking outputs gives same test result. No evidence of useful SEM contribution. Calibration gain range ~2.01–2.14 but ongoing fatigue suppresses test activity. On native-learning stream, test active frames out of 432: fixed 1, calibrated 4, max gain 87, adaptive 2, all zones 179. Calibrated graph alone does not solve physiological shift.

Exploratory offline intervention after pilot results: `r' = r + r(1-r)`, monotonic, endpoints 0 and 1 preserved, maximum multiplicative gain 2, threshold and inhibition unchanged, original actuation unchanged. Use training-calibrated fixed graph. In native-learning streams 178/432 active test frames, 16/108 silent token windows, versus 4/432 and 104/108 with fixed calibration. Recognition 15.74% (frozen: 19.44%, 156/432 active frames). No independent confirmation; this is a receptor transfer sensitivity experiment, not evidence that chemistry should be weakened or bypassed.

## Matched-state causal diagnostic

Separate protocol (no native learning): 6 training and 6 held-out distinct two-token prefixes from the split; for each prefix present all six possible final tokens, not necessarily natural combinations. Restore complete initial state before each prefix, then same post-prefix snapshot before each of six alternatives, including RNG. Assert exported snapshot equality after each restore. Three seeds, input amplitude 1 or 4 times normalized VSA (diagnostic choice after pilot, not production). 2,304 executed physical ticks including repeated prefix/branches, 432 exact restore checks. 108 test alternatives per amplitude, 18 seed/context groups (same six test prefixes across seeds). Readout trained only on training contexts.

| Representation | Distinct four-tick patterns per six alternatives at 1x | at 4x | test acc 1x | test acc 4x |
|---|---:|---:|---:|---:|
| Original mesh | 6.00 | 6.00 | 24.07% | 37.96% |
| All zonal spikes | 1.00 | 1.44 | 16.67% | 22.22% |
| Fixed BSSC | 1.00 | 1.28 | 16.67% | 21.30% |
| Maximum gain BSSC | 1.00 | 1.28 | 16.67% | 21.30% |

At unit amplitude, **all 18 matched test seed/context groups have exactly one zonal binary pattern across six token alternatives**. The nonzero analog mesh patterns differ, but that does not establish semantic usefulness. Same binary inputs are a concrete representation bottleneck for a compiler that consumes them; other inputs (chemistry/routing) may carry information and need separate measurement. At 4x there is partial restoration; it is not an adequate fix. Do not increase amplitude globally in production without physiological safety/robustness tests. Full language path, local thalamic relay and dendritic/soma transfer need direct diagnostic instrumentation before more SEM complexity.

## Reproduction

Use Python, NumPy, Torch, regex; full organism may require PyArrow. Reduced fixture uses test-only PyArrow placeholder if missing, which refuses Parquet access. Do not install placeholder into production. Run from I-05 root:

```bash
python prepare_corpus_05.py /path/to/ziwago_parallel_research_corpus_only.zip --assets /tmp/i05_assets
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run_integration_05.py --assets /tmp/i05_assets --workers 3
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python diagnose_context_05.py --assets /tmp/i05_assets
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python replay_integration_05.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
```

Replay without host or external corpus: 12,960 frames per five modes = 64,800 exact frame matches, 6/6 graph digests, 48/48 temporal head matrices reproduced on current CPU. 50 integration tests passed. `results/summary_05.json`, `corpus_05.json`, `integration_05.json`, `matched_05.json`, `replay_05.json`, six `i05_seed*.npz` plus individual JSON, `tests_integration_05.txt`. NPZ contains short token vectors/IDs and physiological traces, no pickle. I-04 remains intact. No new trained full checkpoint shipped; full-size GPU, full language path, Russian quality, natural next-token prediction, adaptive SEM functional learning and closed-loop action remain unverified.

## Next: I-06 — sensory-to-spike information preservation

Prioritize direct per-stage matched-state probes: VSA -> FO relay/TRN -> basal currents -> soma threshold and pre-reset membrane -> zone event frames. Separate gating and amplitude effects, training/frozen state, time-of-arrival and repeatability; evaluate matched, then continuous held-out natural contexts, including independent samples. Train local input/dendritic pathways with valid physiological constraints and inspect functional transfer, then retest BSSC/SEM and next-token decoder. Do not substitute analog token vectors or explicit class labels for the binary compiler's output. No authoritative switch until reliable temporal generalization and safety tests pass.
