# V43 — immutable vectorized complete-score DHT with native eviction

02:03–02:05 UTC. Builds on V42 and [IBM HDC associative memory](https://research.ibm.com/publications/energy-efficient-in-memory-hyperdimensional-encoding-for-spatio-temporal-signal-processing).
Exact full current address scoring (not native LSH parity), now
uint8 code arrays with FP64 native salience and ID. Immutable
bytes-backed arrays, exact native shard accumulation sequence,
DG Jaccard, threshold and unrounded tie handling. Two independent
fresh native owners, 1024/4096 actual live DHT entries after
64 genuine evictions each, 5,250 actual local physical steps
including two subsequent stale-check writes. 192 same-query
comparisons to scalar native full oracle AND packed V42: 192/192
exact top IDs/rounded scores/shard hits; no evicted ID returned.
New write invalidates snapshot. Two focused tests.

| N | cue noise | native top1/top5 | full top1/top5 | native median ms | vector snapshot median ms |
|---:|---:|---:|---:|---:|---:|
|1024|0|32/32|32/32|.680|.393|
|1024|.10|2/5|16/20|.536|.350|
|1024|.35|0/0|0/0|.498|.343|
|4096|0|32/32|32/32|3.828|.923|
|4096|.10|0/0|10/11|3.246|.780|
|4096|.35|0/0|0/1|3.336|.772|

All counts /32 per condition. Matched actual native stored cue
perturbations; no general memory retrieval benchmark. Vector
snapshot 80 bytes/episode (81920/327680), packed logical 66
bytes each, excludes Python object and transient comparison
arrays. Full scored records 4096/16384; LSH inspected ~1900/7900.
Exact vector snapshot is faster per query but **not end to end**:
96-query build + both exact freshness checks + vector compute
151ms/565ms vs native 61ms/342ms; excluding checks vector only
36ms/81ms. Cost accounting prevents claiming deployable acceleration.
No native physical ticks skipped, no native API mutation or default
activation. Next reduce exact read-window check cost with immutable
receipt provenance, requalify on detached current main.
