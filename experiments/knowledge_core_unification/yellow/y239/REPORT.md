# Y239 — independent Wave15B comparator: retire Y228 search as default candidate

Three new seeds 11159/11161/11171, 192 actual HKB slots, both widths and dense/sparse masks, 72 clean and mixed queries. Full scan, shared coverage bound, shared **Wave15B scalar geometry** and Yellow Y228 all return exact same exposed hit distances/order, tie counts and candidate decisions. Cached source-backed flat comparator has identical top identities and numerical distances (extra flat data not adopted).

| Width/mask | Full | Coverage | Wave15B scalar | Y228 | Flat cached | Exact pages scalar/Y228 (sum) |
|---|---:|---:|---:|---:|---:|---:|
|256 sparse|102.26|96.94|43.11|58.78|2.25|68/69|
|256 dense|101.98|104.64|43.24|61.25|3.46|71/72|
|512 sparse|254.12|240.42|144.36|157.31|2.25|63/64|
|512 dense|245.19|244.35|158.67|164.82|3.32|63/64|

Median CPU milliseconds; 2 repetitions per query, matched in same environment (some concurrent detached qualification). Scalar bound payload 128B/64B at 256/512 vs ~193–195KB/~414–417KB for Y228 plan. **Shared scalar dominates Y228 on measured workloads**: use Wave15B scalar for content search; do not propose redundant Y228 search activation. Retain Y227 counts for witnessed addressed/affine batch, not as standard search metadata. Flat cached typed control still faster; no evidence distributed storage is superior to flat retrieval at this fixture. [Raw timings](results.json), [protocol](PLAN.md). No native activation.
