# G21 – held observational orientation with real delayed physical measurements

Real HAPT: 29 participants, six transition activities, same pinned public
archive. Input = previous and first 16 motion samples only (24D). Future
effect = squared difference of later 32 measured samples after boundary,
two distinct sensor contexts (linear acceleration and angular velocity).
Pairs only within an actor, repeated pair observations share actor weight.
FIT12/CAL7/HELD10 participants disjoint; different entire activity omitted
from BOTH FIT and CAL in each of six panels. Scale FIT-only. This is measured
observational correlation, not an intervention; HKB facts were not fabricated.

Same observations/width for scalar Euclidean, diagonal, rank2/4 random, PCA,
learned effect, shuffled-effect control. Strong constant target-only control
and full PSD (larger budget) included. CAL gate requires >2% gain vs strongest
compact control. **0/6** promotion, median selected/strongest control HELD
RMSE 16.319, larger PSD 17.612. Constant won CAL 4/6, diagonal 1/6, PCA4 1/6.
The compact effect basis (440/856B) did not beat the strong control on CAL;
larger matrix 9,216B did not justify overhead. No semantic, native or
causality result. This explicitly rejects promoting synthetic G11 orientation
success into a general default. Sensor outcome target and task selection
matter; independent observation-group validation remains necessary.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_observed_orientation --hapt /path/to/hapt.zip
