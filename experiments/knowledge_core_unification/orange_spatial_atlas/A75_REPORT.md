# A75 | Degree-adaptive typed C allocation

A74 established a tension between isolated singleton relations and
multi-answer load. Here each observed source-local typed chart receives
a one-complex-coordinate floor and distributes residual width with
weights degree^p (p=0, 0.5, 1), largest remainder, deterministic order.
C has 64, 256 or 512 real coordinates; random phase addresses form
exact prefixes. The per-chart layout and observed cardinalities are
metadata, not a result of semantic inference.

Three fresh OEWN 2025 seeds, disjoint source-entity CAL/HELD partitions,
384 HELD query instances, 1,999 observed target instances, 192 singleton
queries, full 107,519 candidate universe. Noise is a complex perturbation
of norm 0.35 times the chart norm, same underlying random direction
across policies. CAL equal-weights set recall and strict singleton
accuracy across clean and noisy cases. True cardinality is only used
for set recall@k measurement, not an open-world stopping rule.

| Width | CAL-selected powers | clean hits equal / selected | noisy hits equal / selected | noisy singleton equal / selected |
|---:|---|---:|---:|---:|
|64|0,0,0|279/279|201/201|132/132|
|256|.5,0,.5|683/832|644/751|187/170|
|512|.5,.5,.5|990/1346|962/1275|191/179|

All policies selected for deployment comparison preserve 192/192 clean
singletons. The 512 square-root degree policy improves set hits 36.0%
clean and 32.5% noisy but reduces noisy singleton accuracy. Therefore
adaptive allocation is promising but NOT a universal replacement.

For each width, 192/192 actual same-relation deletion and restoration
tests are exact in the frozen layout. Selected layouts protect 7,194,
23,992 and 42,720 unrelated real coordinates. If automatically
rebalanced instead, 114/192 at 256 and 183/192 at 512 applications would
change the layout, invalidating a prior address qualification. Layout
rebalance must remain explicit and separate from local repair.

Next compare noise-aware local energy equalization and bounded floors.
No claim of autonomous semantic discovery, native integration, authority
or equal total system memory. Reproduce with
`python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_degree_allocated_atlas --xml /path/to/english-wordnet-2025.xml.gz`.
Source https://en-word.net/static/english-wordnet-2025.xml.gz,
pin recorded in A75_RESULTS.json (CC BY 4.0 + WordNet license).
