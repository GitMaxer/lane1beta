# W22 compiled exact atom contributions for expandable geometry
Compile W21 actual incremental row basis into immutable per-coordinate
residual/RHS atom tables; no dense per-query feature construction.
Use exact int8 stored field coordinates, int16 accumulation with proven
bound (12 axes, p5), bounded 2048-row chunks. Partial candidate sets
use exact equivalence signatures of residual+RHS contribution per axis
(no probabilistic hashing collision; identical bytes class). Epoch-bound
certificate refuses after any source revision/extension until independently
qualified again. All source/qualification data from fixed fresh synthetic
observations, no final label. Three fresh fixed seeds12101,12107,12109,
256 source observations,128 qualification, 100000 full test combinations
and512 distinct partial candidate queries per seed. Compare exact dense
W21 same 4096 full queries and independent sampled Cartesian (four
uncertain axes×3 candidates) reference with compiled. Measure actual
matched p50 batch latency, compile time, numeric bytes, RSS, stale/invalid
controls, new atom expansion and actual observations, opposite hidden
context limits. No native, no global assertion or public main changes.
