# G55 — exact incremental star bound; engineering tradeoff

Cache current-call per-rival per-block bound terms for one complete
incumbent, resetting when incumbent changes; recompute only on actual
candidate role read. This is purely numerical, never a source lease.
Deterministic row sum independent of batch shape, fixed block sum order.
Added cache 9 B/candidate-block; explicit memory cap includes it, safe fresh
fallback. Final work reserve maintained. All 13 focused tests passed.

Actual HKB 48 panels: all 48 exact source/order/rows/proof parity after
excluding only actual computation counters and explicit cache metadata,
including default and high comparison caps. Weighted explicit positive
base case 12/12 per cap, 756 total actual reads vs 2,124 possible full
reads; both fresh/incremental equivalent, one star enough and no cache reuse.
Equal-weight adverse case 12/12, 2,124 actual reads in either arm.

| Cap / geometry | Fresh → incremental actual star block terms | Reused terms | Median CPU speed |
|---|---:|---:|---:|
| 4,096 / equal weights | 36,558 → 3,420 | 378,576 | 0.64× |
| 65,536 / equal weights | 287,127 → 3,420 | 378,576 | 1.22× |
| Both / strong base | 2,052 → 2,052 per cap | 0 | 0.90–0.95× |

Large term reduction does **not** imply general latency win: fresh default
cap stops repeated work earlier; incremental still pays bookkeeping and
continues evaluating cheap cached bounds. This is optional only for genuine
repeated star evaluation and sufficient work/memory budget. Use fresh or
only a final star for single checks. Same source reads, no semantic or
native outcome. Independent N22 adversarial analysis adds 628 extremal/
weighted comparisons and exact same 759→55 term reduction on an additional
owner with 324 extra cache bytes; no independent CPU claim.
