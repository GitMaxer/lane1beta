# HDC20 — exact incremental SBC sparse score updates

SBC score is sum of counts at modular bound addresses. A verified removal changes each candidate by the number of matching block positions. C++ pointer-posting decrement updates int64 score cache exactly for small removal sets; full recompute for >width/2 removals. All original key rows kept; native owner, source ledger and evidence unchanged. 32 panels ×2 policies, 64 decodes, exact same verified set, proof budget, per-round reports and residual as reference all/priority. Unit test full exact score shadow every round across 3 geometries including nonstandard width, revision/retraction and negative detached counts. No guessed cancellation.

| M | blocks | policy | verified | old/new CPU | old→new full-score rows |
|---:|---:|---|---:|---:|---:|
|512|16|all|2289|0.96×|23590→21504|
|512|16|priority|2280|1.62×|82725→4096|
|512|32|all|3911|0.76×|13457→28672|
|512|32|priority|3958|1.23×|39456→25600|
|1024|16|all|2657|1.09×|54896→61440|
|1024|16|priority|2480|1.71×|197685→8192|
|1024|32|all|5127|0.87×|45002→73728|
|1024|32|priority|5145|1.53×|157181→31744|

Priority rescoring benefits from exact incremental cache but HDC19 priority itself was an unreliable capacity/CPU tradeoff. All-active fresh1 is not generally faster here; keeping already-resolved rows through full rebuild wastes work (clear at 32 blocks). At M1024 matrix+key+posting logical peak ~1.13/1.20 MB, not complete RSS. Do not select priority simply because incremental lowers its cost. HDC21 will remove already resolved/exhausted rows from cached score matrix; int32 safe arithmetic is separately checked. Hardware energy and live native state not measured; no production defaults.
