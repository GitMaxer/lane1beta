# Stage 2 incremental Wave 5 composition and variable-width storage (2026-12-30)

**Status: research candidate, not promotion.** Both CPU seeds completed the matched original native experiment. Base source `369e893d0fe282dd40cdf47124d2b41f60f0de48` includes the hardened state/width-bound feedback adapter. Actual runtime pin `bfe9bdeeaf6550ec7f442672585f58b27d791568a4a3f0ba17ae3dcceeb84673` (238 Python files); sequence bridge SHA-256 `36849988abcba792ce7e57c5bb8b08d98428d441742bedd56743f82c300e7486`; original Wave 5 runner SHA-256 `192d36fe6793b0511ab4ea962dd50a41c1f76fd6f0bc2e060f34c9f6cb504152`. Same full 50,257-token competition and actual native Flat, CPU Torch 2.5.1+cpu, 2×128 disposable owners, single thread. No master checkpoint. No target ID, desired response, output-mask substitution or post-logit intervention enters HMCE2 semantic transport.

## Matched incremental native test

Standalone stock/semantic/sham pilot was negative (see `REPORT_BASE.md`: all 0/16). This test instead retains the actual Wave 5 contrast and ignition, phase-specific sequence frame, native eligibility/retention, and exact causal credit in **both** arms. `full_resonance` only enables the bounded .2 pre-MESH semantic hint on the owner; existing D1–D7 branch profile is identical to `full`. The two arms begin at the same exact owner state for each seed. Warmup content-open and final teaching windows A then B; held cases require independent native free content + EOS, actual native physical frames and complete vocabulary. Four A and six B cases at the final panel; the source cases/targets are the pre-existing Wave 5 experiment (mixed lengths and shared tokens), not an easier new inventory. Existing Wave 5 diagnostic factorial was not rerun. No same-norm rotated cue arm in this sequence-composition test; it tests incremental intervention vs off, not conclusively semantic-direction specificity. The standalone pilot had a fixed permutation control.

| Seed | Arm | A after A /4 | A retained after B /4 | B after B /6 | Total completed after B /10 | Learned EOS /10 | B causal updates /13 |
|---|---|---:|---:|---:|---:|---:|---:|
| 8311 | full | 3 | 2 | 0 | 2 | 5 | 9 |
| 8311 | full_resonance | 2 | 2 | 2 | 4 | 10 | 12 |
| 8317 | full | 2 | 2 | 3 | 5 | 10 | 10 |
| 8317 | full_resonance | 2 | 2 | 3 | 5 | 10 | 10 |
| **Both** | full | **5/8** | **4/8** | **3/12** | **7/20** | **15/20** | **19/26** |
| **Both** | full_resonance | **4/8** | **4/8** | **5/12** | **9/20** | **20/20** | **22/26** |

Source: `results_sequence_seed8311.json`, `results_sequence_seed8317.json`: `seed.arms[mode].after_A.completed_correct`, `after_B.outputs[].completed_correct` grouped by A/B case ID, `after_B.completed_correct/learned_eos/n`, `train_B.route.sequence_credit.updated/calls`. A causal updates/retained = 12/12 for both arms on both seeds; total A+B updates/retention 43/50 → 46/50. Improvement concentrated in seed 8311: it newly generated `sender is first` and verified EOS for both B-train-1 and B-held-1, where baseline continued generating. Patient (recipient) outputs still fail exact closure/content, e.g. `the receiver702` and `the receiver Dres second`. On 8317, exact final score is unchanged, and early A is not improved. Early A is worse overall (5/8 → 4/8). No improvement in final A retention. The small panel does not establish a general performance benefit or resolve shared-token interference.

Observed final panel pre-MESH applied hint calls: 32/40 (8311) and 35/43 (8317); remaining eight per seed withhold for absent evidence. Native winner sums / token calls: 1955/45 → 2101/40 on 8311; 2020/42 → 2075/43 on 8317; compare rates, not unnormalized totals when EOS changes rollout length. No final panel winnerless token calls in either arm. Native physical signals and actual learning receipts changed without direct token-score edits. Same-owner exact rollback and strict no-grant equality (native decision digest, raw output, physical ticks and observed owner state) passed all four arms. Together with the six standalone arms this is **10/10** exact rollback/no-grant checks.

**Critical dimensionality boundary:** across all 138 standalone and 100 sequence route occurrences, the native corpus supplies at most four known scalar cells in the entire 512D format (chart maxima: base 1, text 0, sensor 1, temporal 0, relation 1, provenance 1, analogy 0, continuity 0); these are correlated proposal views, not four authenticated independent sources. The actual corpus has only semantic warning/agent categories and qualified source/role carriers. The constructed global rank 64/256/512 and 384/384 detached retrieval prove representational capacity and controlled identifiability, not acquired native information rank. Full multi-source 64-category acquisition remains open. Missing coordinates and ordinal levels are not fabricated.

Publication includes aggregate exact literal free outputs and decision hashes; the original 36-row per-tick JSONL is privately preserved, SHA-256 `69acb78ab899b1ce6bbe7af13198a49c1ca2a0fb734bc67e8f0541bead863570`. Runs completed 184.5 and 186.9 seconds. `analyze_native.py` verifies completeness and strict rollback; the first pilot's raw checkpoint is separate.

## Real variable-width serialized candidate bank

`packed.Store` writes a versioned binary envelope with schema pin, row count/length, identity, float32 observation payload, packed known mask, uint16 group support and observed chart pins. Rows keep 512D if there is ANY fine-axis support (including under-threshold support), so no support is silently dropped. Simple rows may use 256D. `Store.from_bytes` refuses invalid/truncated/noncanonical records. Reconstruction of all candidate state digests, exact group support, and wire bytes is exact. Index construction still rebuilds dense arrays transiently; not a resident-memory or runtime speed claim, nor a production HKB write ledger. Metadata for learned local metric or external authoritative source records is not included in this bank envelope.

| Seed | 256D rows | 512D rows | Actual serialized bytes | Equivalent full 512D rows | Savings |
|---|---:|---:|---:|---:|---:|
| 8311 | 16 | 32 | 136,320 | 161,408 | 25,088 (15.54%) |
| 8317 | 16 | 32 | 136,320 | 161,408 | 25,088 (15.54%) |

Source: `results_packed.json` exact serialization round trip on the matched synthetic bank from `benchmark.data(seed)`. Not the native memory-system capacity. In the direct-sum Euclidean geometry, the base distance is preserved when extension coordinates are held fixed; adding independent extension observations intentionally changes the higher-dimensional neighborhood. Category ordering is unchanged.

## Regression and recommendation

- `tests_final.log`: **34/34** Stage 2 (11), Stage 1 (12) and upstream SYNARCH (11) controls, including fixed-budget masked readout, exact state/width receipt, packed envelope, true coordinate perturbation rank, local metric inversion and live source conflict/grounding.
- `waves3_6_regression.log`: **55/55** existing Wave 3 branch/evidence/lease, Wave 4 causal credit, Wave 5 sequence, Wave 6 phase tests. Initial run 53 passed + 2 import failures for `test_wave36_prediction_provenance`; adding the existing repository `tests` to PYTHONPATH resolved them without modifying any old mechanism (one unrelated pytest/anyio deprecation warning remains). Run heavy jobs sequentially; no extra GPU claim.
- Baseline qualification and sequence composition are actual native CPU tests, whereas global geometry/rank, packing and broad cross-view prediction are detached tests. All new hooks remain default-off. No main modifications or merge request for runtime promotion.

**Next shared research:** phase- and event-qualified dynamic resonance gain, paired Wave 5 sham/direction control, A retention / patient closure discrimination, native prior-event-conditioned continuity, source-trained acquisition of all 64 categories with independent temporal/relational evidence, sparse packed HKB indexing without dense reconstruction, and local learned metric ablations at equal compute/byte budget. Preserve verified source authority and native credit gates. Do not select a fixed universal 512D chart topology until joint VSA 2.0 calibration.
