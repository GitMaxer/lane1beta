# V361 actual native immutable survivor receipt reuse

Same owner and actual writes, paired randomized refresh order. Initial strict native canonical validation; survivor tuple identity must match, immutable receipt reused only for validated survivors, newly added source/bound tuple types verified. Full live bucket membership proof still before/after. Both delta receipts and exact complete results agree with full rebuild and scalar on 600 actual queries per modality across capacities. Explicit native retract, stale and incomplete delta refusal. Unit controls reject mutable new source and equal-valued replaced survivor atomically. No concurrent lock/ABA, no global version claim.

|Capacity|Store+evict|Queries incl retract|Original delta ms|Reuse delta ms|Full rebuild ms|
|---|---:|---:|---:|---:|---:|
|256|24|300|4.189|2.670|24.908|
|512|24|300|7.742|4.778|41.634|

Source: [Dynamic compressed self-index ESA](https://drops.dagstuhl.de/storage/00lipics/lipics-vol388-esa2026/html/LIPIcs.ESA.2026.6/LIPIcs.ESA.2026.6.html).

Raw machine-readable receipts: [summary.json](summary.json), [raw.json](raw.json).

Research-only, no execution/release permit; no production default, no private/G3/GPU claim.
