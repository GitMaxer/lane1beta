# HDC230 — sign-aware block intervals and exact query-adaptive challenger fetch

HDC228 fixed top-K magnitude columns could not certify raw8921 without dense. New query-adaptive method builds signed per-anchor block min/max over the same TRAIN residual and current c, computes each vocab token's lower/upper full score bound, then fetches only exact high-upper contenders in deterministic batches32. Stop when exact best lower score strictly exceeds all rival upper scores. Conservative finite FP64 slack, every actual dense score enclosure and certified winner independently checked. Same archived native A6/B3 owner panels as HDC227/228, **204** exact replayed actual teacher updates; not new independent raw owners or physical learning.

| Interval block width | fast envelope + projection bytes (FP64) | all 18 old actual first queries | 24 old held noise probes | worst exact columns fetched (old/perturbed) |
|---|---:|---:|---:|---:|
|64|66,816|18/18 certified, every 32 columns|24/24 certified, 23×32 +1×64|64|
|256|29,120|18/18 certified|24/24 certified|96|
|1024|19,712|18/18 certified|24/24 certified|256|

All three widths certify all 18 off-scope B diagnostic inputs too (stock remains source-scoped baseline; this global diagnostic is not authority). Total across widths: 180/180 certified, no false winner; actual held A 6/6 first winners with dense reconstruction, raw8921 restored even though HDC228 static K≤1024 failed. Width64 exact correction evaluation 32/50,257 columns for all calibrated actual A (99.936% fewer exact residual column evaluations), one perturbed query64. Full base scores and full vocabulary envelope comparisons still needed. This is **not** an end-to-end speedup or a native decoder measurement. Fast envelope+projection uses 66,816 bytes for width64; backing dense residual 1,608,224 bytes still required (logical FP64), not magically compressed. The method is an exact winner-selective retrieval contract for a future slower backing store or scoped private correction, not yet faster than resident dense BLAS. Need benchmark actual latency and cold/warm memory/page effects before optimization claim.

[Raw evidence](HDC230_RESULTS.json) · [Preregistration](HDC230_PREREG.md). 2/2 tests passed, including tied/budget refusal.
