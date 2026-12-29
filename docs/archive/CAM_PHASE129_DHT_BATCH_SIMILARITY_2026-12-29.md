# CAM CXXIX — exact batch native DHT similarity

Explicit closed read-only research scope. No default live read path change,
no approximate ANN, no source injection or eligibility relaxation.

The native DHT first probes real LSH buckets and validates actual live
memberships, stale entries and optional eligibility. Only the pure native
similarity computation on these witnessed candidates is moved into a
shard-local array batch. Query-local builds uint16 rows from actual
canonical codes; compiled mode reuses a temporary immutable code matrix
and exact object identity→row association compiled once per closed batch.
Native sparse similarity compares active-position Jaccard, not equal active
values; dense uses exact integer equality count. Return native Python
scalar ratios, preserve exact per-shard candidate order, threshold,
salience accumulation, ties, actual inspected-record telemetry and
native PPR recurrence. Noncanonical/small (<32) groups fallback scalar.
No unverified replacement for custom similarity or external mutation.
Owner/source pinned before and after bounded synchronous query list via
existing streamed fingerprint; no external callbacks.

This is native candidate-scoring specialization, not general ANN or
semantic learning quality. See [filtered vector search research](https://research.google/pubs/filtered-vector-search-state-of-the-art-and-research-opportunities/)
and [window-filtered nearest neighbor search](https://proceedings.mlr.press/v235/engels24a.html)
for related retrieval design tradeoffs.

Frozen source `8660a6b59cc6ef38fbed2123ce26357e0315e9e20eaa0aa6ef1fea71247176b5`.
Raw uncompressed SHA-256 `dde3a0e58b3892a7dff4113cb12241854c52642d8de773c32bf02c79795f3d22`.
Two fresh actual native acquisitions (1801 load8 and1807 load32, 368
physical acquisition ticks), five separately labeled synthetic-input
native storage scale workloads (1811 loads256/1024/4096/9600,
1823 load9600). 32 native query pairs per acquired owner, 128 per scale
fixture; fixed same queries across three arms, two alternated repetitions,
PPR max_iters=3. Exact direct+PPR output dictionaries including inspected
records, scores, chain and source state on every comparison. Mutated/stale
record oracle in focused test. Native physical acquired core unchanged.
704 distinct query pairs; 4,224 actual mode/repeat pairs; 325,329 inspected direct records per complete fixture set. Compiled mode scores 716,508 actual eligible candidate rows, 691,703 vectorized (690,955 unique within their groups), the rest scalar.

| load / seed | query-local direct ratio | compiled direct ratio | compiled whole query loop | compiled complete ratio |
|---|---:|---:|---:|---:|
| 8 / 1801 | .911× | .905× | .876× | .978× |
| 32 / 1807 | .577× | .594× | .807× | .679× |
| 256 /1811 | 1.023× | 1.031× | 1.030× | .974× |
| 1024 /1811 | .923× | 1.082× | .971× | .951× |
| 4096 /1811 | .985× | 1.449× | 1.092× | 1.043× |
| 9600 /1811 | 1.019× | 1.455× | 1.124× | 1.045× |
| 9600 /1823 | 1.022× | 1.466× | 1.111× | 1.045× |

Median paired ratios of two isolated single-thread CPU repetitions.
Compiled large scale improves direct query time 1.45–1.47×, complete
closed batch only 1.045× (4.3% lower wall latency); PPR dominates.
Compiled at 9600 adds 1,228,800 raw array bytes (not full index memory,
identity map additional), setup 147 ms. Query-local no consistent benefit.
Native8/32, smaller scale do not qualify; 32 complete timing skew includes
a long compiled return check on one repeat. Keep explicit research only.
Scale here is synthetic input through real DHT storage, not real trained
9,600-episode organism. No whole model acceleration claim.

Next priority: native PPR repeated normalization and graph traversal
across closed same-snapshot query batches, now that CXXVII supplies a
lower-cost exact boundary pin. Revisit CXXV-era and LXV negative results
without per-query full graph hash, keeping original ordered recurrence.

Verification: 36 focused, 3,641 curated CPU tests (8 skipped, 15 subtests),
1,006 NightLab passed. Archive audit regression included.
