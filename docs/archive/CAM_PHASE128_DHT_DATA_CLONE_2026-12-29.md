# CAM CXXVIII — data-only structural DHT clone

Research-only explicit copy implementation on the closed detached DHT
write path. Existing deepcopy default is unchanged. No live writer,
concurrent mutation, G3, CUDA or release claim.

After CXXV–CXXVII, real owner clone is a remaining cost. Construct
an exact native type without invoking constructor, recursively copy
mutable dictionaries/lists/integer sets while preserving native order,
mutable alias identity within the new owner, and recursively immutable
tuple/value reuse. Primitive values are immutable; no arbitrary object
deserialization, subclass, custom callback, or cycle is allowed.
A tuple containing mutable children is rebuilt, not shared. The
identity memo is released after copy. Exact old and v2 streamed owner
fingerprints and disjoint mutable identities are independently checked
on actual fixture outputs. This is not a copy-on-write concurrent store.

Frozen source `71e47a4522952d2f046d703acda88f0ac935e2ca37f3fcaf5c304a6aa69ccb0c`.
Raw uncompressed SHA-256 `0f2350b85b1d65b340cac2a6f53b3b9843ea028db8646135b82513cd60621653`.
Two fresh actual native acquisitions (1777 load8,1783 load32, 384 actual
acquisition ticks, 40 addresses), four separate scale stress fixtures
(1787 load1024/4096/9600,1789 load9600; synthetic inputs through the real
native DHT API, not actual organism training at scale).
552 distinct detached native writes, 2,208 native write/eviction calls
across two AB/BA repeats and two copy implementations. Whole ordered
native state and both digest schemes equal in every matched outcome.
96 paired actual direct/PPR query comparisons. Complete mutable identity
inventory of each copy and source: zero shared mutable objects, including
49,167 mutable containers in each 9,600-resident initial owner.
The independent audit checks the retained receipts, counters, exact SHA
chains and mutable counts; disjoint mutable identities also tested by
mutating a copy without changing the source. Same streamed v2 boundary
for both complete write comparators.

| load / seed | deepcopy ms | data-only ms | clone ratio | complete ratio |
|---|---:|---:|---:|---:|
| 8 / 1777 | .722 | .373 | 1.94× | 1.028× |
| 32 / 1783 | 2.765 | 1.511 | 1.83× | 1.58×* |
| 1024 / 1787 | 93.93 | 48.59 | 1.93× | 1.012× |
| 4096 / 1787 | 498.77 | 235.27 | 2.12× | 1.065× |
| 9600 / 1787 | 1033.49 | 612.23 | 1.70× | 1.053× |
| 9600 / 1789 | 1062.89 | 603.85 | 1.78× | 1.105× |

Two alternating single-thread CPU measurements; ratio is paired median.
*The small 32-owner complete result is unstable, one baseline run
about 125 ms vs the other 57 ms; do not claim a robust speedup there.
At 9600 overall 4.75–4.84 s → 4.38–4.51 s. Allocation peak for direct
clone via tracemalloc: 49.86–49.95 MB → 52.94 MB (~6% extra); at 1024
4.46 MB → 5.14 MB (+15.45%). Resident memory/RSS and CUDA are unmeasured.

Decision: useful optional exact structural clone, but diminishing
returns for this closed ownership path; keep standard deepcopy available.
Broaden the next phase to native retrieval cost and correct candidate
coverage instead of repeating fingerprint/clone micro-optimizations.

Verification: 52 focused, 3,637 curated CPU tests (8 skipped, 15 subtests),
1,006 NightLab passed. Archive audit regression included.
