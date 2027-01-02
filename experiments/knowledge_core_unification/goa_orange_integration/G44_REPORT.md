# G44 – external synchronized sensor check of relation-only group centering

Independent MHEALTH corpus (official pinned source, acceleration only).
Same six-dimensional observed descriptor per chest/ankle/arm early
window, all six directed device combinations. FIT5/CAL2/HELD3 actors
disjoint, entire activity omitted FIT and CAL, 8 predefined repeat split
seeds. 162,432 held within-actor displacement pairs, grouped by actor.
Same rank2/4/6, same observation budget, strong absolute-fit displacement,
identity and zero controls. Promotion requires >2% CAL advantage AND
both CAL actors individually improve (only two actor groups, limited).

| Rank | Relative promotions | Held wins among promotions | Median raw relative | Median absolute |
|---|---:|---:|---:|---:|
| 2 | 0/48 | 0 | 2.34915 | 2.35212 |
| 4 | 1/48 | 1/1 | 2.34904 | 2.36751 |
| 6 | 1/48 | 1/1 | 2.34927 | 2.36840 |

G43's conditional WISDM improvement does not generally transfer. Most
panels do not justify centered relation complexity versus simple
absolute fitting; selected median remains baseline. Only use task-local
relative chart when independently qualified under real translation
nuisance, not as universal default. This is measured observational
movement, not a causal or medical interpretation, verified HKB fact,
semantic or native learning result.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_mhealth_relative_chart --mhealth /path/to/mhealth.zip
