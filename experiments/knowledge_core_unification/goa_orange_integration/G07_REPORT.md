# G07 — Explicit local chart triplet synchronization

Inspired by [Singer & Wu, connection Laplacian / vector diffusion maps](https://arxiv.org/abs/1102.0075) and [SE-Sync](https://arxiv.org/abs/1612.07386) as geometric estimation literature. This is a bounded **three-map** O(d) spectral relaxation and translation least-squares fit, not the SE-Sync solver or its optimality certificate, not graph search, not globally precomputed HKB geometry. The caller supplies three already selected maps within a declared flat local task context. Reconciliation preserves unioned source pins, refuses parity inconsistency, stale/mixed context/rank failure, and exposes the spectral gap and residuals. True curved holonomy must not be erased by this operator.

Rotational blocks of the symmetric connection matrix contain the measured relative orthogonal matrices; the leading d-dimensional eigenspace is projected blockwise to O(d). A gauge is fixed at A; translations solve all three explicit pair constraints. The model outputs a cycle-consistent candidate, not a law or automatically approved map.

3/3 tests include exact original gauge, unioned source lineage, noisy closure, strong pairwise polar average, incompatible parity and stale refusal.

Real HAPT physical descriptors with deliberate noisy local chart transforms, same 3 independent FIT map sources (4 participants each), same per-map numeric width, independent 7 CAL/10 HELD, 4 seeds × 3 noise scales × injected-noise regime. Compare direct maps, edgewise polar average of direct and alternate supplied route (same map evidence), and joint candidate. Promote joint only if independent CAL mean improves ≥5% over stronger direct/average and no edge worsens >10%.

| Scenario | Direct mean HELD RMSE | Pairwise mean | Joint mean | Joint selected |
| --- | ---: | ---: | ---: | ---: |
| Clean noisy charts | 0.08252 | 0.08221 | 0.08363 | 0/12 |
| One controlled corrupt map | 0.13779 | 0.14924 | 0.12931 | 1/12 |

Joint closes cycles to 1.5e−15, but **cycle closure does not establish accuracy**. Clean data show no joint advantage; corrupt regime shows mean diagnostic gains but independent CAL generally refuses promotion (governed selected policy mean 0.13616). Keep direct/edgewise independent controls as default. Extra numeric working memory reported (dense small local connection matrix, eigenspace and translation solve), no HKB I/O or native evidence. Data participants recur across splits. Full results per panel in `SYNCHRONIZATION_RESULTS.json`.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_synchronization -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_synchronization --hapt /path/to/uci-hapt.zip
```
