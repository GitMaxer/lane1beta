# M62 — независимая физическая геометрия WISDM
Источник [Weiss, 2019, WISDM UCI](https://doi.org/10.24432/C5HK59), CC BY4.0, inner zip SHA256 1cf32e8d3a0ecc101bd299fba22545273dcb7de1c9565e0b7844abdfbc6b1695, outer 6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469. 51 recorded participant,18 activities,20Hz. 906 valid paired activity windows after timestamp-aligned watch accelerometer/gyro, 43 participants complete all18. 12 activity recordings excluded for bounded continuity/alignment, no individual identifiers published in aggregate results, no biometric task. Two separate 10-second windows within same activity; this is **measured motion descriptor, not causal transition effect**.
FIT17, CAL10, held16 participants x18 activities x3 independent splits, no action IDs in physical clustering. K/view selected unlabelled CAL.
|View|K per split|same physical root in two held windows|pair ARI mean|correct action audit window0 /864|window1 /864|
|---|---|---:|---:|---:|---:|
|temporal|2,3,2|826/864|.530|78|75|
|signature|2,2,2|828/864|.840|90|92|
|orientation|2,2,2|819/864|.799|93|93|
|selected orientation|2,2,2|819/864|.799|93|93|
Phase-invariant signature improves ARI cross-window compared with temporal, but unlabelled CAL selects compact orientation; two broad physical regions do not equal 18 actions. Explicit independent dataset replication of M55 coarse domain limitation. Initial large pairwise direct broadcast allocation caused process OOM; exact bounded direct arithmetic M65 enabled complete run. JSON M62_WISDM_PHYSICAL_VIEWS.json.
