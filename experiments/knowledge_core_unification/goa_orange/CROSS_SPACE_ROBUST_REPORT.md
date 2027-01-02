# GOA-Orange · CSA-02: context-specific overlap exceptions

**Status:** detached, candidate-only research component. The earlier atlas
assumed all shared identities could be related by one rigid geometry. In
actual context-dependent knowledge, two verified observations of the same
entity may differ by a *valid* context effect; their HKB facts must not be
deleted, averaged, or called misinformation just because a map fails.

## Mechanism

The robust overlap follows the bounded consensus principle introduced in
[Fischler & Bolles (1981)](https://www.sri.com/wp-content/uploads/2021/12/ransac-publication.pdf)
and uses a simple necessary distance condition motivated by robust registration
such as [TEASER](https://arxiv.org/abs/2001.07715). This is **not** TEASER,
a graph optimizer, a global consensus guarantee, or a new robust
mathematical proof beyond the local distance argument.

1. Reserve independent validation anchors before any model selection.
   Every requested FIT group, including those subsequently withheld, must
   be disjoint from CAL groups. Full-fit proposal first, then at most 63
   deterministic minimal samples (d+1 rows) on FIT; rank guard intact.
2. Select maximal support at fixed residual tolerance, then minimum squared
   inlier error. Refit on support with at most three iterations and require
   a stable membership. The supported overlap must exceed the specified
   minimum fraction and be full-rank.
3. Fit exceptions remain explicit withheld anchors, *not false HKB facts*.
   Never auto-project an excluded source anchor. Validate the map using
   untouched CAL without trimming any calibration exception. Keep every FIT
   receipt (selected **and** withheld), CAL receipt and exact target/source
   typed roles as dependencies. Any relevant source change invalidates.
4. For a rigid sample whose every member satisfies `||Rx_i+t-y_i||<=τ`,
   the triangle inequality implies
   `| ||x_i-x_j|| - ||y_i-y_j|| | <= 2τ` for every pair. A sample violating
   this necessary condition cannot be an eligible minimal sample. Precompute
   one transient boolean n×n compatibility table after the full-fit fast
   path fails; skip impossible samples without changing candidate search
   space. No graph traversal/clique/nearest-neighbour identity inference.
   The unpruned exact matched control uses the same fixed proposals and
   sample-membership requirement.

The fitted rigid parameters are unchanged (d*d+d FP64). The robust policy
and excluded-anchor evidence are extra metadata; this is not equal total
archive memory. The independent requalification reconstructs the exact
map from the current atlas; this numeric reconstruction consumes one
additional rigid fit beyond the consensus solver count.

## Controlled HKB A/B

Run `OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_cross_space_robust`.
Actual HKB owner/typed query implementation receives synthetic declared
two-group observations. Six independent seeds × 2/4/8 dimensions × four
regimes = 72 panels, 1,728 held targets. Fixed fit/cal residual tolerance
.045, noise .006, at most 64 proposals + 3 refits, equal geometric width,
same FIT/CAL/HELD partitions and HKB call budget. Exact equal-parameter
robust ordinary affine least-squares and robust ridge affine
(`fraction=.01` fixed a priori) use the identical proposal generator and
inlier rule, with no rigid-only pair-distance bound. Target HELD queries
are absent from the model atlas and read separately only to score. Model
refusals count as no correct result in the full denominator.

| Regime (18 panels each) | Qualified plain rigid / robust rigid / robust OLS / robust ridge | Held nearest correct of 432, same order | True qualified FIT exceptions / all actual | False excluded FIT anchors (robust rigid) |
|---|---:|---:|---:|---:|
| Clean | 18 / 18 / 18 / 18 | 415 / 415 / 413 / 415 | 0 / 0 | 0 |
| FIT exceptions | 0 / 18 / 15 / 15 | 0 / 403 / 324 / 325 | 60 / 60 | 0 |
| FIT + CAL exception | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 60 | 0 |
| FIT + unseen HELD exception | 0 / 18 / 15 / 15 | 0 / 322 / 258 / 260 | 60 / 60 | 0 |

In the FIT-exception regime, qualified robust ridge and OLS detect 50/60
FIT exceptions with 0 false excluded anchors. Robust rigid gives all
60/60 and zero residual violations on regular HELD (compared with 2 for
ridge and 3 for OLS among their qualified panels). The rigid RMS median
.01369 is 18% lower than ridge .01667; this is a **rigid synthetic
inductive-bias** result, not a proof of universal geometric advantage.
All 18 panels containing a CAL exception are denied independently; no
selective calibration trimming. Their FIT hypotheses alone cannot grant
a qualification.

**Important negative:** all 108/108 unknown held exceptions exceeded the
large-error threshold on otherwise qualified robust maps. These maps
cannot identify a truly new context-specific effect without independent
witnesses. Correct output status remains candidate-only. A later
target-context witness may test the applicability; this stage does not
make that new knowledge available or claim statistical coverage.

## Optimization/evidence cost

All 72 panels' pruned and unpruned rigid variants have exactly the same
FIT status, consensus membership, matrix/translation and CAL result.
Per 18 contaminated panels, 618 of 1,170 unpruned solver invocations
are safely omitted (52.8%); 552 remain plus the same bounded refits.
The clean full-fit fast path needs only two fits and allocates no table.
For contaminated regimes, the final n×n boolean table uses 81/169/441
logical bytes at widths 2/4/8 (temporary triangular computations not
included). Local measured median wall times (milliseconds), pruned vs
unpruned, were 4.63 vs 6.88 (FIT exception), 4.94 vs 6.73 (CAL exception),
and 4.98 vs 6.71 (HELD exception); the clean path is 0.246 vs 0.232 ms.
This is isolated CPU wall-clock, not whole-organism acceleration.
The source-qualified projection's per-coordinate error vs numerical matrix
oracle is <= 5.56e-17 (float64 operation ordering); the HKB journal remains
byte-identical. Exact fitted map parameter bytes are unchanged 48/160/576;
the extra serialized robust map metadata costs roughly 0.84–1.99 KB on
these panels, in addition to the HKB receipts (see JSON). No energy claim.

Run the 14 combined true-HKB contract tests:
`OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_cross_space_robust experiments.knowledge_core_unification.goa_orange.test_cross_space -v`.
They include exception retention and guarded no projection, stale excluded
source refusal, pruned-vs-unpruned exact parity, CAL independence, bounded
no-supported-consensus refusals, clean fast path, forged map rejection,
unknown source refusal, and all prior atlas tests.

No runtime activation, HKB change, graph search, or free-generation claim.
