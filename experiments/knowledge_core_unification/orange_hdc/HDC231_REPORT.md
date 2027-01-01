# HDC231 — actual warmed CPU latency: certified retrieval not faster than resident dense

Two historical raw native score-anchor archives, seed8921 and9081, exact pre/post native replay and original first-score pins (same data as HDC230); 6 actual old source queries per owner, nine warmed query repeats per method with rotated ordering, concurrent independent native experiment active. Timed stage starts from already available base score vector and dual coefficients; excludes original feature/readout computation, backing preparation and source authorization. The deterministic threshold top-k preserves the prior stable-sort certification and exact winner; all measured searches certified.

| median of per-query medians, µs | raw8921 | raw9081 |
|---|---:|---:|
| dense resident |1,527|409|
| stable-sort certified resident |25,341|15,854|
| deterministic top-k certified resident |11,466|5,774|
| dense warm mapped (copy then score) |4,665|3,555|
| deterministic top-k warm mapped |10,316|5,717|

Top-k removes ~55–64% of stable-sort latency here but remains much slower than dense resident (7.5×/14.1×) and warm mapped dense (2.2×/1.6×). CPU jitter substantial, no whole-runtime performance claim. Both mapped searches request exactly32 columns ×4 FP64 entries=1,024 B of logical payload, scattered over 28–31 logical 4KiB pages (114,688–126,976 B page upper count) versus dense1,608,224 B backing, but **not** measured cold physical I/O. Fast projection and envelope66,816 B separate. Thus dense resident preferred for ordinary speed; certified retrieval could be useful for exact audit or expensive backing transport, not a proven latency optimization. No production enablement, no energy claim. [Raw timing](HDC231_RESULTS.json), [preregistration](HDC231_PREREG.md), one component tie/equivalence test pass.
