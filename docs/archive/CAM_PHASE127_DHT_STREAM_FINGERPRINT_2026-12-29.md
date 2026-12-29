# CAM CXXVII — byte-identical streaming canonical DHT fingerprint

Explicit implementation choice for the existing CXXVI canonical_json_v2
fingerprint. The framed_v1 default and CXXVI buffered v2 option remain.
No new digest scheme; absolutely the same canonical bytes and SHA.

Use a bounded subtree freeze (8,192 input nodes per attempted chunk) and
C JSON encoding for each accepted subtree. When the input exceeds the
node limit, split its original typed dictionary/list/tuple representation
in order, preserving exact delimiters; native integer sets are sorted and
chunk-encoded. Hash parts immediately rather than retaining a complete
18 MB serialized buffer and large typed tree. Boundary is input nodes,
not a hard byte limit; an individual string or sorted integer set has
its own finite allocation. Invalid scalar, invalid Unicode and nonfinite
values reject exactly as buffered v2. Tests compare literal bytes at
different chunk sizes and types. No arbitrary writer or callback admitted.

Frozen source `3624cbe007bc00c4e306274321f9cf8be3eca5de6708c207ab277942acfc987a`.
Raw uncompressed SHA-256 `e9480fa2d70f0fb074ace7325a203b2f60aab64b3b4c0f5a7fb7cb297cfdb85a`.
Two fresh actual native acquisitions (1741 and 1747), 40 real addresses,
396 physical acquisition ticks excluding pilots. Four separate synthetic-input
native storage scale workloads (1753 load1024/4096/9600;1759 load9600).
552 distinct detached native write operations, 2,208 calls across two
alternating repeats and both implementations. At every fixture entry and
post-write result, compared every streamed chunk to the corresponding
original buffered byte slice, verified complete byte count and same v2
SHA, and cross-checked old framed logical digest. Entire native owner
state identical, exact 96 paired post-write DHT/PPR queries. Acquired core
unchanged. Independent receipt audit validates explicit implementations,
same scheme, hashes, byte lengths and paired native accounting.

| Load / seed | Buffered pin ms | Streamed ms | Pin ratio | Buffered complete ms | Streamed ms | Complete ratio |
|---|---:|---:|---:|---:|---:|---:|
| 8 / 1741 | 0.60 | 0.74 | 0.81× | 38.97 | 39.20 | 0.99× |
| 32 / 1747 | 2.60 | 4.65 | 0.56× | 51.34 | 58.12 | 0.88× |
| 1024 / 1753 | 125.73 | 130.64 | 0.96× | 536.87 | 552.77 | 0.97× |
| 4096 / 1753 | 569.52 | 528.67 | 1.08× | 2307.92 | 2124.24 | 1.09× |
| 9600 / 1753 | 1555.53 | 1180.21 | 1.32× | 5599.63 | 4828.07 | 1.16× |
| 9600 / 1759 | 1480.38 | 1200.63 | 1.23× | 5511.16 | 4827.44 | 1.14× |

Single-thread CPU, paired median ratios; synthetic scale rows are not
full organism learning. Timed complete includes identical owner checks,
clone and write loop; extra byte comparison outside timing.
Python allocation peak, measured separately with tracemalloc:
- 1024: 9,670,885 → 792,707 bytes (−91.80%).
- 9600 seed1753: 101,872,332 → 473,464 bytes (−99.535%).
- 9600 seed1759: 101,742,307 → 463,656 bytes (−99.544%).

At 9600 the exact initial stream is 18,444,132 / 18,456,763 bytes,
136,783 chunks, largest measured chunk 8,204 / 8,561 bytes. No claim
of total RSS or VRAM reduction: this specifically measures Python
fingerprint allocations, not the resident DHT or cloned owner.
Small native workloads are slower with streaming; do not activate for
every call. Large 4096/9600 closure benefits in both time and peak.

Decision: keep explicit research option, promising for high-capacity
bounded closure under memory pressure. Next inspect remaining large copy
and repeated closure costs or pivot to a different memory retrieval
bottleneck; no weakening of exact identity checks.

Verification: 47 focused, 3,632 curated CPU tests (8 skipped, 15 subtests),
1,006 NightLab passed. Archive audit regression included.
