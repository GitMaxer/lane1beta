# A96 | Continuous spherical mixture geometry and unknown-cardinality cleanup

Actual WISDM measured gravity directions from distinct source participants
are superposed numerically (2/4/8 points, amplitude measured norm/9.81).
This is not a naturally simultaneous scene. Full 4096 Fibonacci
sphere candidate grid, calibrated rate/threshold and one-pass vs NNLS
peel, 12 maximum returns. No target count or target locations used at
cleanup; 5° candidate exclusion only. Three fresh CAL/HELD participant
partitions, 216 HELD mixtures, 1008 actual observed directions represented
per noise panel. Hungarian matching within8° is evaluation only.

| width / family | clean TP/FP/exact mixtures | .25 relative noise TP/FP/exact | .5 noise TP/FP/exact |
|---|---:|---:|---:|
| sphere64 |668/128/89|671/127/89|637/162/87|
| FPE64 |907/82/157|862/151/144|765/408/109|
| sphere256 |951/24/160|959/20/162|953/31/159|
| FPE256 |980/10/184|978/13/184|977/17/183|
| sphere512 |977/18/176|976/23/175|976/21/175|
| FPE512 |975/9/178|979/10/180|980/10/179|

FPE better at most widths/conditions, spherical64 low coverage.
Spherical512 approaches FPE512, but close direction mixtures remain
difficult and false candidates remain. No source identity/authority or
new acquisition claim. Distinguishing value of intrinsic sphere code:
apply actual measured gyro rotation to linear C superposition without
decoding directions, compare independent re-encoding of rotated source
mixture. 36/36 checks per width, max arithmetic discrepancy
6.56e-15 /1.39e-14 /1.29e-14 respectively. Actual sources, rotation
of a constructed mixture numerical counterfactual only. FPE
reconstruction comparator not claimed equivariant. A97 addresses
continuous off-grid refinement rather than adding dimensions alone.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_spherical_mixture_atlas --root /path/to/wisdm.
Source https://doi.org/10.24432/C5HK59 (pinned archive).
