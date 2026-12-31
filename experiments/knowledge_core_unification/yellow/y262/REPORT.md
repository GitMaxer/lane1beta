# Y262 · Sharp Cartesian events without exponential tensors

When the event is an intersection of per-facet categorical subsets (or its complement), reduce each facet to its event probability. Combine the explicitly qualified independent full-strength subset into a single block using a product; unknown couplings remain arbitrary between blocks. The sharp Fréchet interval is [max(0,Σp−(k−1)), min p] across blocks; complement reverses the endpoints. Every feasible Bernoulli event coupling extends to the original categorical block distributions via conditional sampling. Thus there is no need to construct 3^n cells. O(n) per event, bounded up to 64 facets and 512 requests in one fresh same-owner joint read; precompute eight subset probabilities per facet.

72 actual current ExperienceCore panels, 3 seeds ×256/512D ×3/4/8 actual facets ×4 paths, mixed declared branches. 1152 event bounds, 816 independent oracle checks (768 direct 3/4 LP and 48 explicit 6561-cell sparse 8-facet LP). Maximum discrepancy 6.01e−13. Two tests cover same-owner correction refusal, actual eight facets, independent product at 64 mathematical facets, zero/complement and randomized LP checks.
- At 16-event actual owner read, median elapsed 7.95/7.93ms vs 46.31/53.66ms LP for 3/4 facets (5.81×/6.70×). At 8 facets 16 event group ~8.73ms, 2-event explicit LP ~199ms (different event count, no ratio claimed). CPU interleaved with native calibration; not organism gain.
- Isolated 8/16/32/64 facet bounds median .064/.124/.244/.500ms, no 3^64 tensor; actual distributed M path exercised at 8 facets, 64 is only math scaling. Arbitrary non-Cartesian events remain Y261 bounded LP or refuse.

No factual or execution authority, no independent dependence assumptions beyond admitted branch subset. Mathematical bounds not calibrated confidence.

Reproduce: `OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.yellow.y262.test_rectangle`; `python -m experiments.knowledge_core_unification.yellow.y262.benchmark /tmp/y262.json`. [Raw data](results.json).
