# G18 — Conservative product-simplex tightening (negative result)

G17 ambient ball bounds are broad. Exploit that each observed HKB facet is a point in a known three-vertex simplex, not an arbitrary ball. Bounded directed coordinate interval propagation from exact simplex inequalities and componentwise overlap ±epsilon (a conservative superset of L2 error hypothesis), with outward numerical slack, yields a feasible-coordinate bounding box. Intersect its squared-distance interval with the earlier orthogonal ball. This does not fill the complement; no proof of actual held overlap error or formal floating machine certificate. Incompatible hypotheses refuse. Two new tests check 50 random feasible product-simplex points and a constructed near-vertex case where the upper bound tightens, plus invalid geometry. The random cases show no guarantee of improvement.

Actual HKB rank-limited fixture from G17, same 27 queries ×12 held candidates in each declared epsilon scenario. **0/648 candidate distance intervals strictly tightened**, median interval width ratio 1.0, same possible winners 12/12 and no separated winner. True distance coverage unchanged (317/324 for eps0;324/324 for declared eps .045). Median elapsed time increased 1.15×/1.13×. Thus do not promote this simple box propagation over G17. The only benefit is controlled near-vertex cases; a coupled target uncertainty solver or, preferably, explicitly acquiring independent target evidence is required before a confident rank. No graph search, native or HKB write.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_simplex_bounds -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_simplex_bounds
```
