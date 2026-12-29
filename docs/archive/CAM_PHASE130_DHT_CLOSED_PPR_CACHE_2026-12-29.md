# CAM CXXX — exact closed-batch native PPR adjacency reuse

Research-only synchronous same-snapshot query list; no live cache,
concurrent mutation guarantee, temporal-policy mixing, G3 or release claim.

LXV demonstrated that normalized native adjacency can be reused exactly,
but per-query full graph SHA made it slower. CXXVII provides an exact
lower-cost streamed owner pin, and CXXIX shows PPR dominates the large
read batch. Here use the original native query-local dictionaries as
lazy reusable dictionaries **only within an explicit closed bounded
same-owner query list**. Each actual reached row is normalized by the
existing native ordered scalar method on first demand. Rows reused
exactly on subsequent native calls; episode and concept stages separate.
No PageRank recurrence, order, threshold, parent paths, rank/tie breaking,
source query, or native graph mutation changed. Full owner/source pin
before/after; no callback, no cache retained outside scope, no metadata
or temporal context. Cache rows/edges bounded. Four matched modes:
native, compiled candidate similarity only, PPR cache only, both.

Related research [dynamic personalized PageRank](https://arxiv.org/abs/1603.07796)
and [LXV archive](CAM_PHASE65_NATIVE_COMPILED_PPR_2026-12-28.md);
this experiment uses exact unchanged native finite-iteration result,
not an approximate incremental algorithm.

Frozen source `d77d997c9da3cd98c37bb7dc3910864a554ecf254171d0f79a1905cfcefbe90b`.
Raw uncompressed SHA-256 `693b429a6af1c98c23068a0455e4daadc600eb2045fd328bc0776d303e205a2f`.
Two fresh actual native acquisitions (1831,1847 at 8,32 real addresses,
382 physical training ticks excluding pilots), five separately labeled
synthetic-input native DHT workloads (1851 load256/1024/4096/9600,
1861 load9600). 704 unique direct/PPR query pairs, 5,632 actual mode/repeat
pairs (four arms, two alternated orders), three native PPR iterations.
All native direct results including inspected records, ranked episode
scores, graph chains and concept chains exact; original full owner SHA
and acquired physical owner unchanged. Independent audit validates
actual scope receipts, normalization row counts, query outputs, timings
and equal candidate accounting.

| Load/seed | Native episode rows | Cached | Native concept rows | Cached | PPR-only complete ratio | Both full ratio |
|---|---:|---:|---:|---:|---:|---:|
|8/1831|256|8|490|18|1.017×|1.018×|
|32/1847|1,024|32|800|25|1.337×*|1.195×|
|256/1851|11,084|256|1,900|320|1.162×|1.144×|
|1024/1851|65,274|1,024|6,460|1,054|1.758×|1.600×|
|4096/1851|142,962|4,096|24,700|4,160|1.635×|1.665×|
|9600/1851|164,870|9,600|57,682|9,664|1.334×|1.412×|
|9600/1861|162,837|9,600|56,021|9,362|1.273×|1.404×|

At full capacity, combined graph-query cost ratio 2.18–2.27×,
direct+PPR kernel 2.08–2.14× and complete bounded loop 1.40–1.41×.
Normalization row counts reduce 222,552→19,264 and
218,858→18,962 (~91.3%). These counts are not all graph edge visit counts.
Cache accounted shallow bytes approximately 29.5–29.6 MB at full capacity,
plus 1.23 MB compiled candidate matrix when combined (identity map extra).
At load1024 PPR-only is better than combined due setup. At 8 no
meaningful speedup. *32 small timing unstable, one baseline long outlier.
Ratios are median of paired runs, complete includes exact boundary checks
and compile setup. All large loads are synthetic inputs via actual native
DHT methods, not full physical organism at this capacity; no whole-model
speed claim. Native8/32 witness exact transfer of acquired addresses.

Decision: useful same-snapshot exact PPR cache for repeated closed batches,
not a blanket live optimization. Next examine exact ordered sparse
propagation itself: preserve scalar float64 sum order, pruning, parent
first-witness and chain semantics in a vectorized/CSR experiment. Reject
if even one raw recurrence result diverges or memory/setup negates gains.

Verification: 28 focused, 3,645 curated CPU tests (8 skipped, 15 subtests),
1,006 NightLab passed. Archive audit regression included.
