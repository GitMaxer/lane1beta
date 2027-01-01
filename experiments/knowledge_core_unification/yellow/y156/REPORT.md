# Y156 actual fixed-feature SGD order noncommutativity
Qualified Y140 q6 actual native seed3809, all21 actual scored
updates in12 source blocks; missing events not invented. Original
teacher x @ actual W score is byte-identical to observed native
50,257-wide scores (max error 0); recomputing CE error and tiled FP32
SGD in original order reproduces all21 before/after W hashes, final
matrix exact. This validates the fixed-feature decoder arithmetic,
not alternate physical trajectories.

| Ordering of same actual blocks | Distance from native final W | Frozen current source utility | First correct using actual prior B read | First correct using observed q6 final read |
|---|---:|---:|---:|---:|
| Actual |0|10.42584|18|20|
| Historical slot replacement |.02901|10.21249|18|20|
| Reverse |.04498|9.78798|18|20|
| Rotate1 |.01336|10.27757|18|20|
| Rotate6 |.03028|10.15488|18|20|

All have18 current-source positives,0 crossing/floor losses.
Actual observed final held mean margin .07470; alternative
.06404/.04387/.06788/.06153. Actual q6 order is better in this
limited fixed-teacher measure, but not a single lost top1 compared
to other orders when scoring same physical read. Consequently a
different native complete speech result in Y151 cannot be explained
by merely permuting THESE fixed local directions/error dynamics;
new teacher/read states and guard context may be crucial. Actual
same-current-read effect (18→20) distinct from physical drift.
No alternative physical or native EOS simulated; no oracle order
selection, no default/main/shared.
