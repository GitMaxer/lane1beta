# G17 — Conditional distance intervals with explicitly unknown target complement

CSA07 returns only source-qualified overlap coefficients and basis/origin, not invented full coordinates. For candidate `x` satisfying the conditional overlap hypothesis `||Q(x-o)-z||≤ε` and conservative simplex-product radius `R=sqrt(2m/3)`, decompose query into known projection and orthogonal complement. Bound the latter norm by `sqrt(R²-max(0,||Qo+z||−ε)²)`, use triangle/reverse-triangle bounds for orthogonal residual and overlap error, and refuse incompatible overlap hypotheses. No mean filling; exact epsilon must be declared, CAL residual is **not** a guaranteed bound on HELD. Inward/outward finite tolerance is explicitly numerical, not a formal machine proof. A possible-winner set is conditional on the assumptions; a unique winner is allowed only if its upper bound strictly excludes all other lower bounds and no requested candidate was refused. This is not a global metric for changing contexts.

Actual HKB KnowledgeBody.read/Frame rank2 scoped projections, 9 controlled unequal-width panels (6→4/4→6/8→12), 27 observed query anchors ×12 withheld target candidates per error hypothesis. Query source frame re-read exactly; other full target values not read until detached audit. Two tests cover 1,000 random admissible completions, incompatible overlap, actual scope read count and stale query refusal.

- ε=0: 317/324 true held distances within conditional bounds; **7 misses expose projected-coordinate error**, so it cannot be assumed exact.
- ε=.045 declared scenario: 324/324 contained in this fixture, 27/27 true nearest inside possible-winner set. This is empirical coverage, not a guarantee of actual overlap error. Median possible set **12 of 12** and zero separated winners in either arm. A conservative ball is too weak for confident ranking here; do not promote as top-k decision or silently replace unknown directions with mean. Actual HKB reads 1,971 per arm; detached held audit separate.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_partial_distance -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_partial_distance
```
