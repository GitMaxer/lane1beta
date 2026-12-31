# CPU Stage 1 results — HMCE2 microzone fibres

**Qualification:** pure CPU NumPy research, real SYNARCH / UKC / Atlas read-contract regression; not Flat native spiking acquisition, organism language quality, or learned knowledge capacity. Source baseline: merge `1466a388693949fa81d573f4146b23086faf61aa`. Results recorded 2026-12-30. PyTorch unavailable in this executor. Previous Wave 6 sources are retained in branch history; its unfinished native raw receipts were not promoted to evidence here.

## Matched source comparison

Seeds 8311, 8317. For each configuration, 384 held in-bank queries total (192 per seed; 96 light + 96 sparse-noisy per seed), 48 unrelated synthetic OOD queries (24 per seed). Same source-7 observations, training group support, labels and held queries for all resolutions; 3/5-anchor coarsening preserves scalar polarity, level and mask but loses fine occupancy. Rank and decision are separate. A correct *candidate* is not a source-authorized answer.

| Geometry | 256D correct / wrong / abstain | 512D correct / wrong / abstain | Cascade correct / wrong / abstain | 256D occupancy MAE |
|---|---:|---:|---:|---:|
| 3 regular | 377 / 4 / 3 | 377 / 4 / 3 | 377 / 4 / 3 | ~0 |
| 3 ordinal | 375 / 7 / 2 | 375 / 7 / 2 | 375 / 7 / 2 | ~0 |
| 3 regional | 376 / 7 / 1 | 376 / 7 / 1 | 376 / 7 / 1 | ~0 |
| 5 regular | 379 / 4 / 1 | 380 / 3 / 1 | 380 / 3 / 1 | .0621 |
| 5 ordinal | 370 / 9 / 5 | 377 / 7 / 0 | 377 / 7 / 0 | .0825 |
| 5 regional | 363 / 10 / 11 | 377 / 7 / 0 | 377 / 7 / 0 | .0888 |
| 7 regular | 358 / 13 / 13 | 382 / 0 / 2 | 382 / 0 / 2 | .0937 |
| 7 ordinal | 367 / 9 / 8 | 377 / 7 / 0 | 377 / 7 / 0 | .0946 |
| 7 regional | 364 / 10 / 10 | 377 / 6 / 1 | 377 / 6 / 1 | .0952 |

Source: `results_matched_source7.json`, `results[].routes[mode].regimes.{light,sparse_noisy}.{candidate_correct,candidate_wrong,abstain,n}`, summed over seeds; codec `widths["256"].occupancy_mae` then mean over seeds. MAE measures the loss relative to the **already selected K resolution**, not loss against the original source distribution. Regular simplex emphasizes separability; ordinal weighting better preserves ordering: extreme/adjacent anchor distance ratio of regular = 1.0, versus 1.655 for K7 ordinal at full width. Region = 1.226. Topology sensitivity is a real trade-off, not settled by accuracy on this narrow task.

### Regular 7 anchors: per-seed outcome

| Seed | 256D correct / wrong / abstain | 512D / cascade correct / wrong / abstain | OOD abstention |
|---|---:|---:|---:|
| 8311 | 184 / 3 / 5 | 192 / 0 / 0 | 24/24 |
| 8317 | 174 / 10 / 8 | 190 / 0 / 2 | 24/24 |

Both modes' held query denominator 192 each seed. Full 512D ranking top1 = 384/384, but two low-margin queries withheld by policy. 256D→512D shortlist retained true candidate on all these 384 queries; 3,072 fine candidate comparisons vs 18,432 exhaustive (8 vs 48 per held query), plus 18,432 cheap coarse comparisons. This is **6× fewer fine comparisons, not 6× faster**; actual elapsed seconds for the matched K7 regular route over both seeds and all queries incl. OOD: .444 cascade vs .310 exhaustive. Python control and allocation overhead dominates at 48 candidates. Need larger matched banks and fixed-budget index benchmarks. No misrouted OOD candidates were accepted on these weakly related OOD controls, but that is not calibrated open-set reliability or general immunity to false acceptance.

## Codec / geometry bounds

- 24/24 constructed exact scalar aliases per seed/configuration across both datasets. A 64D polarity cue alone is insufficient. The category labels remain identical; a scalar of zero does not establish neutral or absence.
- All nested prefix, level recovery and mask checks passed. Maximum exact-basis absolute occupancy error observed across all 36 runs: 3.405e-8 (float32 payload). At 256D, K5/K7 retain only two of four/six contrasts: remaining information is lost. For all six K5/K7 topology configurations, an explicit nullspace pair produced an ambiguous 256D candidate and was separable at 512D. This is a constructive non-injectivity result, not a population-wide collision estimate.
- 256/512 payloads with 64-bit mask: 1,032/2,056 bytes excluding schema pin, source receipts and IDs. 512D has no inherent independent evidence or exponential memory gain. For K3, 512D replicates the same information with zeros in reserved slots.
- Separate per-K synthetic dataset (`results_independent.json`): same topology pattern, e.g. regular K3 377/384, K5 376/384 full, K7 382/384 full, but examples differ between K counts so that table must not be used as cross-resolution evidence. Each of the two result files has 18 rows (nine geometry configurations × two seeds), per-regime counts/denominators, timing, codec and nullspace diagnostics.

## Regression and native boundary

`tests.log`: 23/23, 12 new tests plus 11 existing SYNARCH microfield tests. The live contract test uses the real repository's UKC/Atlas fixture: a wrong high-ranked candidate cannot override grounded target; a revised source makes the prior interval a conflict and invalidates the old read frame; forged grounding refuses identity. Separate tests check exact neutral vs mixed polarity, unknown masks, strict schema/levels, group-balanced prototype fit, tie and low-coverage abstention, nested widths, lossless triad bridge, coarsening and masked SDR. First two test invocations failed import setup (missing relational_fiber and then vendored_frontier on PYTHONPATH); fixed the environment paths, not source contracts, then all passed. Nothing in this package claims Flat native semantics, physiology, or GPU transfer. New implementation does not modify any existing runtime file after the merge.

**Recommendation:** begin the shared interface with regular triad 256D for simple acquisition and adaptive precision 512D for richer distributions. K5/K7 remain research alternatives. Keep hierarchy/ordinal metrics for neighborhood and compositional tests rather than selecting one universally. The next design must calibrate level acquisition, learned category-specific geometry, schema/transform versioning, and native causal readout with actual Stream A/MESH/Flat and 256/512 HKB researchers.
