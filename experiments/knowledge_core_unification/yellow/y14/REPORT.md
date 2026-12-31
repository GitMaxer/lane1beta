# Y14 — exact bounded witness independence predicate
Current shared cf7679d. Actual shared FactSlotRegistry originally tests whether any two positive source observations have mutually distinct declared group, source ID and raw SHA. Copied testimony can create quadratic refusal even when every observation has a distinct source ID/group because raw SHA remains identical. Preserve exact original criterion, not new source authentication. For n≤2048 current originally qualified observations, each observation has one bit; group, source and raw SHA masks. A pair exists iff some union of its three matching masks misses at least one active bit. Proof: a missing bit is an observation distinct on all three original coordinates, and every such witness corresponds to a missing bit. No partner label output or new trace/row authority. All original negative/conflict/evidence digest/permit gates preserved, Y11/Y13 exact source current proof retained; bounded snapshot, no persistent authority cache.

21 tests PASS (includes inherited dense source/span contracts and independent algebra). 4681 exhaustive sequences of length 0..4 over all 2×2×2 triples exactly matched literal pair search. Real copied raw fixture (different IDs/groups, same raw bytes), both original and candidate refuse insufficient independence; adding one separately observed raw witness qualifies, revocation invalidates existing permit and returns insufficient. Same group, same source and same raw each independently block.

| actual copied raw observations | profiled raw SHA calls stock / bitset | stock→bitset complete qualifier wall speedup |
|--:|--:|--:|
|64|4290/322|11.25x|
|256|66306/1282|27.63x|
|512|263682/2562|82.62x|
|1024|1051650/5122|151.27x|
|2048|4200450/10242|261.99x|

30 exact original-vs-two-candidate status/slot/digest comparisons on actual current source registry, all copied raw refused; three alternating trials per size, prebuilt structural index; actual source evidence constructed synthetic, not authentic external truth. At cap2048 bitset vs Y13 span alone 51.43x. CPU single qualified component, worst-case copied evidence rather than universal speed, no organism timing, release or authority activation. Original sources unmodified.
