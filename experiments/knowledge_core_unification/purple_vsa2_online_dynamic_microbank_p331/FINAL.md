# P331 — all native-gain online controls signed off
Three matched isolated arms, frozen global W, real native credit, exact restored actual evaluations.
|Arm|Actual ticks|Local updates|Final A norm|Training access marker|Final old/new/held|Original replay old/new/held|
|---|---:|---:|---:|---:|---|---|
|adaptive-structured|640|60|3.797|37/64|0/0/0|6/0/0|
|fixed-structured|639|5|0.458|3/64|5/0/0|6/0/0|
|adaptive-dense|634|59|4.043|38/64|0/0/0|6/0/0|

All three P331 gates fail. Dynamic allocation gives more valid local credit than fixed (60/59 vs 5), but native gain underutilizes A. Dense actual eval markers were absent on 80/80 across initial, live and original replay, despite training marker38/64. This is physiological/access-dependent and not merely an isolated weight norm comparison. P332 tests fixed 12× local learning gain under exact same global W. No production activation.
