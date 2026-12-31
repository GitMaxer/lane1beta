# Y240 — known erasure Walsh Gram downdate, exact refusal parity

**Detached candidate.** Three fresh seeds 11243/11251/11257, 48 actual source-backed states, two widths, three explicit Wave15B affine packing modes, first two actual blocks, five erasure levels and three independent masks = 540 panels. 325 successful original SVD recoveries and 215 original refusals; candidate agrees on every status, all 325 successful via downdate, maximum numerical difference 4.07e-14. 126 rank-budget refusals without attempting an invalid solve, 89 condition fallbacks (all ultimately refuse). 2/2 focused tests include exact erased row/Gram identities, corrupt live coordinate refusal and stale source. No original missing content supplied to decoder; current memory integrity checked separately, erasure recovery remains candidate-only.

| Width/mode | Clean | 12.5% | 25% | 37.5% | 50% |
|---|---:|---:|---:|---:|---:|
|256 redundant|18/18|18/18|18/18|3/18|0/18|
|256 balanced|18/18|18/18|18/18|0/18|0/18|
|256 dense|18/18|16/18|0/18|0/18|0/18|
|512 redundant|18/18|18/18|18/18|0/18|0/18|
|512 balanced|18/18|18/18|18/18|9/18|0/18|
|512 dense|18/18|18/18|9/18|9/18|9/18|

512D dense data include a partially filled second block; the 9/18 high-erasure recoveries do **not** establish resilience for fully dense payload. Actual occupancy matters. Same measured whole-generation check on both paths; aggregate clean speed 1.47–2.30×, 25% erasure successful redundant/balanced 1.22–1.53×, near condition failures at 37.5% slower due fallback. Solver does not improve rank or resilience, only computation. Use stock when boundary behavior dominates, no forced decoding. [Raw panels](results.json), [protocol](PLAN.md).
