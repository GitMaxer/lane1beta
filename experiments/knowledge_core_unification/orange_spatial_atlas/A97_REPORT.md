# A97 | Continuous off-grid refinement by local rotation generators

A96 fixed grid cleanup misses close observed directions. Use actual
measured WISDM source mixtures from A96, same 3 participant-disjoint
CAL/HELD partitions and same calibrated spherical bandwidth. After each
residual peak selection, fit nonnegative amplitudes, compute analytic
SO3 tangent Jacobian from local generators, perform up to three damped
Gauss-Newton updates, accepting only monotone residual decreases.
No observed direction or true count is supplied to candidate selection.
Output cap remains 12. CAL chooses exclusion and threshold; all choose
5° and .25. This is post-research refinement on the A96 held source
protocol, not a fully independent confirmation (A100 fresh partitions).

Pooled 216 HELD mixtures, 1008 observed atoms per noise condition:
| C width | noise | fixed TP/FP/exact | refined TP/FP/exact |
|---:|---:|---:|---:|
|256|0|951/24/160|974/0/186|
|256|.25|959/20/162|976/0/188|
|256|.5|953/31/159|979/159/142|
|512|0|977/18/176|982/0/192|
|512|.25|976/23/175|982/0/192|
|512|.5|976/21/175|983/3/192|

At C512 .25, close-direction (<12° separation) TP262→268,
FP9→0, exact13→17. At256 .5 false peaks increase sharply: continuous
optimization fits residual noise. Zero false observed outputs at clean
and moderate conditions is **not a truth or universal false-positive
guarantee**. Preserve source evidence independently. A100 uses fresh
partitions and residual-aware stop calibration. Unit tangent Jacobian
agrees with central finite difference and monotone refinement improves
synthetic numeric residual. No native execution.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_spherical_offgrid --root /path/to/wisdm.
Source https://doi.org/10.24432/C5HK59 (pinned archive).
