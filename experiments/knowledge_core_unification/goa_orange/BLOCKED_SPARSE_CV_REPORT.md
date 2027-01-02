# CSA23 — participant × activity blocked FIT selection

**Decision: research control, not a deployment default. Stop adding sparse selection variants on this evidence.** A synthetic leakage trap is corrected by blocking both axes, but WISDM real participant/context transfer did not benefit overall. No HKB facts, native runtime, graph search or decoder changes.

## Protocol

Same pinned WISDM UCI 507 descriptors and disjoint public/audit shards as CSA21/22 (see `SPARSE_OBSERVED_MAP_REPORT.md`). Coarse participant/activity matched phone/watch recordings, not synchronous paired observations or independent physical truth. For each of six original splits and two device directions: 10 FIT actors, five independent CAL actors, 16 HELD actors; 12 known / six held activities. Candidate grid identical to actor-only CSA21 (177 subset×rank searches per family, same ridge grid and full ridge control). Random seed = FIT shard seed +100003 fixed in code. Five FIT actor folds × three activity folds, 15 intersections; training excludes ALL rows of held actors OR held activities; validation only the intersection. Every FIT row evaluated exactly once; aggregate row losses by original actor, one vote each. FIT-only standardization and model selection performed inside each fold. Refit once on all FIT; independent CAL acceptance unchanged, no CAL retry; held target physically separate, both arms' source predictions committed before audit access. This is nested FIT-selection plus independent outer holdout evaluation, not unbiased nested CV risk for selected family.

All 12 families had exact candidate parity; 1,410 FIT rows, 1,410 intersection evaluations, 8,460 excluded-axis rows summed across folds, minimum 8 training actors and 8 training activities. 10,800/10,800 CSA21 prior numerical rows and prior source commitments exact. 22,896 aggregate arm/context rows. A controlled categorical lookup with otherwise transferable noisy signal selected lookup on actor-only CV and transferable block on blocked CV. This is only a constructed control.

## Real transfer

The table aggregates best sparse across its same five budget/rank configurations, then matched simple prefix/correlation controls. Counts are repeated model-case evaluations, not independent samples. Correct = within the existing independently calibrated projected acceptance criterion; `served` retains explicit unknown complement and is not fact authority. Diagnostic RMS mean over configuration summaries, includes unknown-target mean filling only as a numerical diagnostic.

|Device/scope|Actor-only best correct / served / total|Blocked best|Actor-only RMS → blocked RMS|Blocked prefix correct|Blocked correlation correct|
|---|---:|---:|---:|---:|---:|
|phone→watch known|1506 / 1746 / 5655|1320 / 1545 / 5655|.768 → .794|1811|1800|
|phone→watch held activity|803 / 936 / 2855|796 / 967 / 2855|.885 → .905|998|910|
|watch→phone known|2236 / 2394 / 5655|2130 / 2283 / 5655|.679 → .694|2428|2318|
|watch→phone held activity|768 / 869 / 2855|734 / 822 / 2855|.856 → .854|729|875|

Best subset switched 41/60 decisions. Blocked FIT time 22.996s versus actor-only 15.370s aggregate (1.50× slower; median family 1.67×). This includes all candidate fitting setup and excludes held audit. Static prefix/correlation ordering remain FIT only and retain same candidate rank/λ selection budget as each family. Upper-budget dense full controls, equal-budget max affordable dense rank and dense mean retained on both arms; different budget cohorts are not pooled as if equivalent. Full-input mean remains strong when affordable and full observed packet read remains preferred where cheaper (CSA21). Blocking both axes is a more relevant transfer evaluation, not evidence that the new selection procedure should replace simpler robust controls. Preserve original selector, no claimed superior learned geometry in these sensor descriptors.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_blocked_sparse_cv --shards /path/to/goa-sparse-downstream --prior experiments/knowledge_core_unification/goa_orange/sparse_downstream_results.json.xz
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_blocked_sparse_cv
```

The compressed result preserves folds, both FIT candidate scores, source commitments, per-arm per-context outcomes and controls. Public archive/shards stay external; SHA provenance documented in CSA21. Component result only; neither HKB nor native execution authority.
