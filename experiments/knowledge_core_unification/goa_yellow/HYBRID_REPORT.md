# GOA-YELLOW · selective exact clique bounds, frozen FIT/CAL/HELD

## Motivation and method

A single fixed maximum-clique operator is sometimes expensive. We evaluated
a deterministic local policy that chooses exact cardinality/degree-only
or greedy-color prefix bounds inside branch-and-bound. It can change the
choice within a search. Shared incumbent and necessary-degree pruning
are identical for adaptive and new static variants. Every route is computed
from observed current candidate count, edge density, maximum induced
degree and required improvement; no future or oracle data at inference.
The proof of pruning correctness does not depend on the route heuristic.

For improvement by k vertices, each vertex of any improving clique has
induced degree ≥ k−1. Iteratively peeling vertices violating this bound
cannot remove a member of an improving clique. Greedy independent color
classes give a safe bound on a clique size (at most one per color);
cardinality bounds are trivial. The search certifies optimum only on
complete traversal or a witness meeting the full graph-size bound; no
partial result is promoted.

The locked protocol SHA256
`ae09c2ce2469c5c175a1e54a1b1ca909de832fec28d64a294a472487ed0639a4`
predates implementation. Six fixed rational adaptive rules and four static
controls compared; the CAL score selected A and the strongest static
`always_color`. The selection file was written before generation of any
HELD graphs. FIT rankings are not used to optimize held outcomes.
Construction, validation and result verification are measured separately;
all shared greedy seed, core peeling, route selection and coloring work
charged inside the same search meter. The meter is a deterministic
algorithmic convention, not exact CPU instructions, physical ATP, or wall
time. Original and new algorithms use the same scalar/bit-word convention.

## Correctness

`python -m unittest -v test_hybrid_clique`: **4/4 groups passed**:
1,100 all simple graphs up to five vertices ×8 new policies = 8,800
independent exhaustive cardinality checks (with deterministic repeat);
32 conflict-labelled random 6–12 vertex graphs ×7 budgets ×8 policies =
1,792 additional oracle/cutoff cases, plus true mixed-route fixture and
tampered-receipt tests.

Benchmark: 440 graphs, 880 graph-budget cases across FIT=240,
CAL=240, HELD=400, 6,800 evaluated policy rows, independently witness-
verified and deterministically repeated (13,600 solver invocations).
Known truth 2,040 policy rows (disjoint/multipartite/overlap-chain);
1,693 complete with zero wrong optimum, every cutoff retained valid bound.
Seed permutations of structurally deterministic families are ordering
robustness, not independent topology diversity. Random families use
distinct seeds and random graph instances. No raw HKB or native data.

## Selection and independent held results

| Policy | FIT complete/240 | CAL complete/240 | HELD complete/400 | HELD witness sum | HELD work sum |
|---|---:|---:|---:|---:|---:|
| Original color | 139 | 142 | 235 | 4,907 | 4,474,752 |
| Original uncolored | 95 | 96 | 160 | 5,230 | 5,980,692 |
| New always color | 160 | **159** | **265** | 5,148 | 3,924,287 |
| New never color | 122 | 127 | 202 | 5,146 | 5,276,682 |
| A (CAL chosen) | 156 | **156** | 259 | 5,160 | 4,040,344 |

**Adaptive policy A fails the preregistered success gate.** Against frozen
static always-color, it certifies 259/400 vs 265/400, uses 2.96% more charged
search work, but returns 12 additional witness vertices in aggregate
(+0.23%). Per-case quality (certification first, witness size second):
14 wins, 377 ties, 9 losses. This does not rescue the primary certification
regression. Actual mixed color/size decisions occurred in 175/400 held
cases, so the negative is not merely an unused mechanism.

Family-specific certification regression: sparse p=.08, 33/40 vs35/40;
planted tight clique with sparse background, 28/40 vs32/40; other eight
families equal completion. Near-multipartite witness sum 680 vs681.
No post-hoc threshold/family retuning and no claim that adaptive routing
beats strongest static.

**The new static exact solver is independently promising.** Relative to
original colored solver: 265/400 vs235/400 complete (+30; 34 gained,
4 lost), witness sum 5,148 vs4,907 (+241; 46 larger,4 smaller), 12.30%
less charged work. Median measured solver-only latency .12754 vs .22795 ms
(on this process, observational). Original uncolored has larger aggregate
incumbent 5,230 but only160 complete; its anytime quality is still a
distinct control. New always-color does not dominate every case. No
automatic production/default activation.

## Integration recommendation

Retain adaptive rule A and all nonwinning candidates as detached/default-off
research controls. Offer new static core + bitset coloring as an opt-in
combinatorial operator after HKB/current-source adapter qualification; use
the frozen existing solver as fallback/comparator for anytime quality.
Learned top-level GOA routing should estimate empirical *quality gain per
budget*, not assume that density alone establishes an advantage. Future
inner-search policies should model observed incremental bound utility
(e.g. expensive color-call payoff vs pruning), calibrated on new untouched
graph families; this experiment must not be retroactively tuned. No
native RACR, neural plasticity, HKB truth, or global geometry change.

Evidence: `HYBRID_PROTOCOL.md`, `HYBRID_SELECTION_LOCK.json`,
`HYBRID_BENCHMARK.json` (column schema, all 6,800 compact rows, paired
family results, separate setup/verification timings),
`hybrid_clique.py`, `test_hybrid_clique.py`, `benchmark_hybrid.py`.
