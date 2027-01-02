# GOA-Orange · CSA-09: exact FIT-group rank and lambda selector acceleration

**Status:** detached opt-in numerical selector, not yet the default strict
source/cold-capsule selection path. No new geometry, authority, HKB read
cache or hidden target complement. This improves the *cost of deciding*
which partial map to use.

## Mechanism and strict parity

A profile of a prior 12D WISDM FIT panel found .132s total selection,
.103s candidate-family construction, .069s in 805 temporary immutable
`RankMap` constructors (validation/copies), .013s actual SVD calls.
Pure CV folds never leave the selector. Refactor one shared exact
numerical family (used by the existing strict selector, unchanged
arithmetic) to accept a private factor factory. Fast candidates are
contiguous local P/Q/t arrays, not publishable candidate-map objects.
Validate largest SVD basis per ridge fraction before any smaller
rank is scored; all smaller Q and isometric P are exact direct slices
of this same checked basis, so inherit orthogonality. Validate private
factor shapes and finiteness; nonfinite or invalid score/basis falls back.
Identical weighted data/group folds, SVD, linear products, objective,
grid and rank-selection policy. Near numerical tie between fractions,
between ranks, or near compact one-SE boundary falls back to original
strict selector. **Final selected maps always reconstructed by original
strict fit and complete RankMap validation**. No fewer mathematical
candidate fits/SVDs are claimed.

None of this bypasses source guard: actual HKB ranked map and capsule
still use existing strict selector. As regression, all 72 prior CSA-07
panel/model statuses, including **31/31 previously admitted source-qualified
map certificate digests**, were independently regenerated using the
refactored strict numerical factory exactly. Cold capsule tests still
pass. Fast selector is available only as a numerical research helper.

## A/B on prior evidence, exact final values

Run `OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_rank_selection_fast --descriptors descriptors.json --hapt /path/to/pinned/hapt.zip`.
Same WISDM descriptor SHA as CSA05/06 and raw pinned HAPT source as CSA04,
plus actual source HKB support reads on unequal-width synthetic
rank-limited fixtures. WISDM known activities + FIT participants only;
HAPT known transitions and direct outer-endpoint FIT participant pairing,
no held edge training; HKB FIT anchor support queries only (no CAL/HELD),
including shared-group coalescence. Strong dense grouped ridge with identical
FIT data compared for time/memory, different rank budget; no quality claim
from speed test. All repeats alternate execution order locally.

**204/204 panels / 444 exact repeated comparisons**, identical FIT group
score tuples (not just argmin), every rank's chosen lambda and final map
digest, best/compact rank and numeric factor bytes. No fallback on these
empirical/fixture panels; dedicated exact-tie test exercises fallback.
Across one instance of all panels, 76,464 CV candidates scored both ways.
Strict creates 76,464 fully validated temporary map objects; fast checks
22,768 shared bases, scores all 76,464 private candidates and builds
the same 900 strict final-family maps. No reduction in actual model
hypothesis count or training observations.

| FIT source / case | Panels | Strict median ms | Fast median ms | Dense median ms | Median per-panel speedup, numerical only | Including source setup median speedup |
|---|---:|---:|---:|---:|---:|---:|
| WISDM matched rank ridge | 12 | 112.34 | 63.77 | 30.06 | 1.82× | 1.81× |
| WISDM shuffled rank ridge | 12 | 118.62 | 63.32 | 30.31 | 1.86× | 1.85× |
| WISDM partial isometry rank family | 12 | 20.24 | 11.41 | 29.98 | 1.78× | 1.74× |
| HAPT known rank family | 72 | 39.95 | 23.49 | 1.52 | 1.71× | 1.71× |
| HAPT held-edge endpoint FIT ranks | 72 | 39.49 | 23.17 | 1.55 | 1.70× | 1.70× |
| Actual HKB 6→4 support | 6 | 49.14 | 27.51 | 5.44 | 1.78× | 1.60× |
| Actual HKB 8→12 support | 6 | 55.77 | 38.43 | 7.36 | 1.63× | 1.46× |
| Actual HKB 64→64 support | 6 | 71.26 | 47.25 | 38.60 | 1.49× | 1.34× |
| Actual HKB 64→128 support | 6 | 141.90 | 80.21 | 76.99 | 1.31× | 1.22× |

Timings local single-thread CPU wall clock, shared machine, not guaranteed
speed at other hardware. Actual authoritative HKB FIT setup includes
query extraction and exact source-group coalescence: 1,408 HKB calls
total, 352 per width case (not reduced by selector); median setup included
in the rightmost row ratio, data loading separate. WISDM setup is fixed
descriptor extraction from cached verified source previously loaded and
FIT scaling, HAPT setup array selection from parsed actual source; no HKB
calls. Numerical selection fast in 194/204 panels (all WISDM and HKB,
66/72 endpoint,68/72 known HAPT). Dense ridge still often much cheaper
because it does not search a rank grid; selector acceleration is useful
where measured **partial-factor memory** advantage merits rank search,
not a blanket claim of dense-model compute superiority. Selected numeric
factor byte costs remain exactly unchanged; artifact records dense and
best/compact rank bytes per panel. No energy/native claim.

## Regression

`OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_rank_selection_fast -v`

Tests: exact score/final map parity across random ridge/isometry group
folds, actual unequal-width HKB support with shared-group coalescence,
exact tie falls back strict, plus all existing cold capsule and partial
rank contract tests. Any future fast source-path adoption should retain
same exact output/certificate checks and current source/CAL validation,
not cache group permissions. Complete JSON result reproducible with
source digest and split seeds.
