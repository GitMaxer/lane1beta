# HDC05 — exact bitmap filtering of native SBC DHT addresses

## Mechanism and integration boundary
Native `SBCVSAShardedHippocampus` stores 16-block symbols in four modalities and ranks only LSH-bucket candidates. Existing `HistoricalExactDHT` already implements the complete exact metric. This experiment extends that historical-only reference (not live owner or native defaults) with a bitmap threshold index inspired by [Kaser & Lemire](https://arxiv.org/abs/1402.4073), [extended study](https://arxiv.org/abs/1402.4466); related exact hash search: [Norouzi et al.](https://arxiv.org/abs/1307.2982). For normal shards sum symbol-equality bitmaps, retain ≥ceil(B/4). For DG, distinguish inactive symbols, use 5×intersection ≥ query active count + candidate active count, with nonzero intersection; active-count bitmaps make this an exact threshold. Score retained positions with the old scalar math and order, not a new metric. Dense fallback uses the historical scan when over 25% of shard-position budget. The immutable supplied row inventory is validated, but no current owner authority is inferred from historical geometry.

## Results
24 actual native DHT instances, 4 seeds × 3 resident populations × 2 distributions; 384 queries, 16 evictions in each panel. Rows are controlled synthetic addresses stored through real native APIs, not real organism semantic episodes. Every bitmap and adaptive returned tuple (raw score, ID, contributing shards) exactly equals existing packed complete-scan oracle. Native LSH used its maximum 4 probes. Native vs complete retrieval is a different search scope, not a same-output implementation swap.

| residents/distribution | target top1 exact / native LSH | target top5 exact / native | shared top5 members / exact count | adaptive CPU vs packed scan | adaptive/LSH time |
|---|---:|---:|---:|---:|---:|
|256 IID|64/47|64/49|121/320|5.34×|0.28×|
|256 clustered|64/46|64/51|136/320|2.91×|0.62×|
|2048 IID|64/46|64/48|127/318|13.16×|0.12×|
|2048 clustered|64/45|64/51|98/320|3.28×|0.90×|
|9600 IID|64/42|64/45|133/318|6.15×|0.29×|
|9600 clustered|63/35|63/41|67/320|1.97×|1.50×|

At full 9600 capacity, exact candidate filter evaluated 5.57% IID / 18.92% clustered shard positions. Bitmap integer payload median 4.02/3.95 MB, construction .119/.123 s (not full object RSS). Dense fallback triggered 3/64 clustered queries; raw index overhead is meaningful. Build time not included in query comparisons; no write/eviction maintenance or device measurements, no current source lease. Target top1 is not 100% in clustered set even for complete metric. All exact vs LSH differences are reported, not silently changing native behavior. Promising optional historical search candidate; next native step should measure actual resident geometry and amortization, lifecycle before any live adoption. Phase HDC06 begins separately with source-conditioned MAP modulation of actual physical readout, independent of this DHT diagnostic.
