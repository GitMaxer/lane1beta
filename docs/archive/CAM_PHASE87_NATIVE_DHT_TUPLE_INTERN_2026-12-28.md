# CAM LXXXVII: exact resident native DHT immutable tuple interning

## Mechanism
Previous LXXV exact archive code-table reduces stored SBC checkpoint bytes, not live tuple ownership. Native DHT resident slot-code, episodes_vsa and shard-bucket structures repeat equal immutable integer tuples. For an explicit disposable quiescent DHT snapshot, validate canonical exact tuples and full logical bank SHA, build a temporary value→canonical-tuple map and stage replacement containers containing the same values/saliences/episode IDs/order. Verify complete logical digest *before* mutation, replace the three corresponding native owner subtrees, release lookup map, verify exact logical digest again and measure actual distinct tuple object identities. No persistent dictionary, no lossy code, no approximate similarity, no extra candidate injection and no default live hook. Does not deduplicate arbitrary mutable containers, preserve external aliases or promise concurrent mutation safety. This is a one-shot compaction; later native writes may introduce new equal tuple owners.

Research context: [VSA capacity analysis](https://arxiv.org/abs/2301.10352) addresses representational dimensions, not Python object overhead. [Linearithmic VSA clean-up](https://proceedings.mlr.press/v284/liu25b.html) compresses different codebook structures; [NeuralZip](https://arxiv.org/abs/2610.09916) and [Brevis](https://arxiv.org/abs/2608.02162) motivate exact reuse or reversible representation in other storage media. Here exact sharing only within three resident native code structures. No new codebook or memory capacity result.

## Actual independent audit
Fresh seeds877/881/883 ×8/32, 1,130 actual native learning ticks, 120 native stored episodes, 288 actual matched Life ticks per arm and 120 matched direct/PPR graph queries, native SWR exercise preserved exactly. Complete owner logical SHA unchanged across compaction, actual native exercise exact. Further matched subsequent ordinary native training110 ticks per arm, raw receipts and full normalized runtime state identical; only declared wall-clock/cache normalization. No persistent cache needed. Actual shallow object sizes on the measured host using sys.getsizeof for unique tuple owners only; not all containers, integer referents, transient staging/hash memory, allocator RSS or GPU memory.

| actual native resident load | prior unique tuple owners | interned owners | prior shallow tuple bytes | after shallow bytes |
|---|---:|---:|---:|---:|
|8×3 |384|158|64,512|26,544|
|32×3 |1,535|578|257,880|97,104|
|aggregate |1,919|736|322,392|123,648|

Exact logical references1,919 unchanged, distinct tuple values736 unchanged, each unique value one owner after compaction. Narrow shallow owner bytes −61.65% aggregate; not whole process memory. After native subsequent write some duplicates reintroduced:2015 references,772 distinct values,808 tuple owners/135,744B. Shows need periodic explicitly measured compaction if selected rather than claiming permanent interned identity.

Separate actual native DHT-only store fixture (not full organism): 64/256/1024 actual stores, 32 direct/PPR pairs each exact versus original DHT, all three cases narrow tuple shallow bytes −33.33%. At1,024 stores12,288→8,192 distinct tuple owners,2,064,384→1,376,256B with exact logical source values. Standalone native store already has some sharing prior to our one-shot compaction; fully restored organism fixture duplicates more tuple owners. Actual native archive codec LXXV measures different costs; do not sum percentage reductions. No whole RSS or speed claim and no G3. Selective exact runtime memory candidate; profile staging peak, object identity assumptions and real persistence before adoption.

Source pin2be625b4027834c3b1c57dacee9fe26de4ea0ef6de8af0f009f03d7dde92aba7; [raw gzip](cam_phase87_dht_tuple_intern_2026-12-28.json.gz) SHA 6fa496987fa756aa6d84fe3489da44f05c867fe9e30ec1f866c0f0002ed9365d; [independent audit](cam_phase87_dht_tuple_intern_audit_2026-12-28.json) SHA c461e92de7a5f1d3802f2b92df9b1e4e2d6fac6c18a1bdc438dae6f06b685048.

G3_tested=false; release_permitted=false.

## Local gates
Focused 1 passed. Full CPU contract selection plus CAM tests: 3,424 passed, 8 skipped, 15 subtests (423.54 s). Separate NightLab/native generation selection: 1,007 passed (89.63 s), not additive.
