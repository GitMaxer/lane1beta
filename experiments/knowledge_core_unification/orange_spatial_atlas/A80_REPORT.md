# A80 | Continuous rotor wire versus independently measured interior gravity

A63 compressed a numerical gyro path; A64 qualified actual endpoint
gravity. A80 joins these without fitting to interior accelerometer
outcomes. Source: actual WISDM same-device time-aligned accelerometer
and gyroscope (51 participants), first eligible 64/128-step window per
participant/device/activity, fixed quasi-static endpoint filter and
at least one same-filter interior measurement at every eight-sample
grid opportunity. 1,199 observed windows, 12,467 interior witnesses
(phone676/7874, watch523/4593). Gravity provides partial orientation
only; yaw unobserved, dynamic acceleration proxy imperfections remain.
Interior samples are related within participant, not independent trials.

Use the chronological sign convention from A64, time-weighted SO(3)
dynamic programming on **gyro only**, then actual normalized-time
quantized endpoint/FP32 rotor wire. Uniform intervals are equal-byte
controls; commuting segment-sum control uses fewer bytes and discrete
sample interpolation, not a fully equal continuous wire. No outcomes
choose segments. Per-window mean chord error averaged by device:

| device | segments | uniform wire | optimal gyro DP | commuting |
|---|---:|---:|---:|---:|
| phone | 2 | .06542 | .06301 | .08218 |
| phone | 4 | .04932 | .04515 | .06133 |
| phone | 8 | .03929 | .03768 | .04748 |
| phone | 16 | .03547 | .03589 | .04026 |
| watch | 2 | .12575 | .12084 | .16110 |
| watch | 4 | .07875 | .06682 | .11056 |
| watch | 8 | .04548 | .04423 | .07155 |
| watch | 16 | .03791 | .03749 | .04997 |

At four segments (78 B numeric time-rotor wire), gyro-only allocation
reduces measured proxy error 8.5% phone and 15.1% watch versus uniform.
At sixteen segments, uniform boundaries happen to align with the interior
measurement grid; global path-optimal segmentation is not always better
at those points (phone slightly worse). Full gyro path baseline equals
.03547 phone/.03791 watch; identity .12150/.25658. Optimal wire does
not infer actual hidden motion or future pose. The endpoint remains
by construction a retained gyro integral, not independently learned
through the target. Independent source proxy supports the value of
chronological continuous geometry under a compact budget and limits
claims about numerical objectives.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_physical_rotor_wire --root /path/to/wisdm.
Source https://doi.org/10.24432/C5HK59 (pinned archive in code).
