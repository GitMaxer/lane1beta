# CSA13 — group-deleted sufficient statistics for direct ridge FIT-CV

## Mechanism

Multirow participant groups must have equal weight, rather than counting
each repeated measurement as a vote. For group j, store its means and
second moments relative to one temporary group-balanced FIT origin.
For the fold omitting group j, subtract its contribution from the
sum, divide by the number of retained groups, and recenter:

`G_-j = (sum(G_i)-G_j)/(m-1) - mu_x,-j mu_x,-j^T`,
`C_-j = (sum(C_i)-C_j)/(m-1) - mu_x,-j mu_y,-j^T`.

Every positive regularization fraction uses this **fold-local** covariance
scale tr(G_-j)/d. Compare stacked direct solves against one
eigendecomposition per fold plus diagonal shifts. The zero-fraction
weighted-design least-squares path is unchanged. Ambiguous score gaps,
deleted-group cancellation, huge common offsets, nonfinite factors and
workspace bounds use the original grouped CV. Final numeric map is
always constructed by the original exact reference fit, after choosing
fraction from FIT only. Approximate CV scores are diagnostics, **not**
exact source receipt values; guard is empirical/conservative, not formal
interval certification. HKB source extraction, current-source
qualification, facts and native interfaces unchanged.

A one-row-per-group workload delegates the original CSA04 exact path,
with no asserted optimization. Immutable arrays and deterministic numeric
map digest. Benchmark HKB fixture digest binds actual current extracted
FIT scope, ordered support component group assignments and exact numeric
map; **audit-only**, not a new HKB authority receipt.

## Exactness and performance

142 primary panels, 10 additional explicit high-workspace synthetic
panels, **680/680 bitwise final map/fraction comparisons** against strong
original grouped direct ridge (two solvers per repetition). Actual held
numeric prediction parity where present, 24 actual HKB current source
fixture scopes (96 comparisons), no HKB mutations. 1,408 HKB reads, setup
count unchanged; synthetic generated support is not public-world truth.
Max selected-score numerical deviation shown below (non-exact CV values).

|actual source scope|panels|reference median ms|spectral median speedup|including setup|fallback|
|---|---:|---:|---:|---:|---:|
|HAPT pooled six transition groups|12|15.78|3.20×|2.90×|0|
|HAPT single row/group|72|1.49|0.91×|0.91×|72 delegate|
|WISDM matched grouped|12|30.35|2.97×|2.90×|0|
|WISDM within-context shuffle|12|29.14|2.94×|2.87×|0|
|HKB 6→4|6|11.37|2.64×|1.41×|0|
|HKB 8→12|6|12.00|2.55×|1.33×|0|
|HKB 64→64|6|21.20|0.56×|0.78×|4 score gap|
|HKB 64→128|6|45.29|0.68×|0.77×|5 score gap|

Direct positive-solve alternatives: HAPT multirow2.89×,
WISDM matched2.80×/shuffle2.76×, HKB low widths2.36–2.46×. Strong
negative at high HKB widths from conservative score-gap fallback;
do not enable by default there. Max score deviation WISDM matched
5.996e-14 (solve) /1.599e-14 (spectral); all chosen fractions and final
maps exact. Work accounting actual no-fallback primary HAPT:144 group
statistics,144 zero-weight paths,1,008 positive direct solves or144
eigensystems. WISDM matched+shuffle 480 groups/zeros,3,360 solves or480
eigensystems. Reported counts are once per panel, not total repeated
timing runs. Failed attempts retain attempted counters and add exact
fallback CV count. Workspace estimate logical bytes, not RSS or energy.

### Large synthetic timing, memory sensitivity

Default16MiB workspace: 12→12 512–1,024 rows, spectral3.37×, solve3.10×;
64→64/128 and128→128 exceeded cap and correctly deferred to reference.
Optional128MiB explicit budget, 64 independent groups:
- 64→64 spectral2.05×, solve1.56×, conservative workspace22.25MiB.
- 64→128 spectral1.86×, solve2.18×, workspace33.25MiB.
- 128→128 spectral1.83×, solve1.60×, workspace77.25MiB.
All exact chosen maps, two seeds each, no fallback on these high-budget
panels. Do not equate time savings with memory savings. Setup included in
reported controlled table; this is numeric FIT work, not whole-organism
latency or hardware power.

HAPT pooled across transition contexts is a numeric optimization stress,
not a new physiological predictive claim. WISDM pairing remains coarse
actor/activity, not synchronized independent truth. Actual HKB fixtures
use exact authoritative FIT reads before numerical selection; never
skip current-source read validation.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_grouped_ridge_fast  --hapt /path/hapt.zip --descriptors /path/atlas-descriptors.json
```

Additional explicit workspace test calls `large(128 << 20)` then
`summarize(rows)` in the same module. Two result files contain exact
source hash pins, per-panel timings and counters. Six new tests cover
unequal counts, grouping repetition, exact final byte parity for both
solvers, spectral/score/offset/workspace fallback, immutable maps,
single-row reference and invalid group inputs. Combined CSA01–13:
**64/64 tests pass**; no integration default changed.
