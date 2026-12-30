# Y115 actual independent ONSET/STOP experiments localize remaining bottleneck

Reuse exact Y102 held feature vs W decomposition and Y103
per-position full-vocabulary source read trajectory on both
actual Y101 and Y107 3803 raw runs. Same exact matched initial
W/current source bank and 36 held cases. Prior Y86 read strictly
aligned comparator, all raw chains independently qualified.
Full native score errors at most2.685e-6.

| Arm | Frozen source prior positive→final | Frozen held W-only positive | Native final first/complete | Prior held lost | W-only negative among lost | Frozen source positive among lost |
|---|---:|---:|---:|---:|---:|---:|
| Y86 stock |26→24|24|22|5|4|1|
| Y86 teacher trust |26→28|28|23|5|2|3|
| Y86 strict read aligned |26→28|28|25|5|2|3|
| Y101 relaxed ONSET |26→28|28|25|4|2|2|
| Y107 joint STOP |26→32|32|25|5|0|5|

All frozen prior positive source margins preserved in Y107,
six newly positive under actual W; no crossing in any of
21 native update steps (including STOP). Y101 strict .05
ONSET losses24 but no .01 crossing, STOP other losses13/5
crossings. Y107 STOP .05 other losses12, .01 losses/crosses0;
original teacher guard preserved. In Y107 all5 actual lost
held prior positives have *positive* W-only held and frozen
source margin after training, none W-only negative. All108
previous Y86 and 72 new held reads changed features. For
Y107 mean pre/post read cosine .99162, mean absolute read
effect .06471 and W effect .20472. Thus actual current
frozen source certificate now solves its own local job
without breaking learned EOS, but physical read dynamics
remain insufficient for stable complete speech. The hypothetical
32/36 frozen-feature result is never substituted for live
25/36; causal interpretation limited because actual physical
features depend on learning trajectory.

Next prioritize training-source-only current probe refresh,
same physical training dose and exact source provenance.
No use of held features for online correction or gating.
