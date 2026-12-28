# V377 actual exact scalar/batched query dedup crossover

Fixed1536 actual queries per arm, 1,2,4,16 uses of the same distinct real receiver codes, one immutable or four native write-separated windows. Unique total vs within-window unique count distinguished. Neither scalar nor batched dedup caches across writes. Actual initial 1753 owner ticks and 1781 independent receiver ticks, 144 actual mutation ticks, 48 stores/capacity evictions. Every complete scored result agrees with full rebuild; every eighth checked against independent scalar native similarity. Stock approximate retrieval separately labeled. Inclusive local CPU setup+refresh+read time; no concurrent lock or ABA; numerical scratch budget not process RSS.

|Copies|Windows|Unique codes total|Unique codes first window|Delta ms|Scalar dedup ms|Batched ms|Batch dedup ms|Full rebuild ms|Stock approximate ms|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|1|1536|1536|398.78|429.78|334.25|315.41|291.56|411.00|
|1|4|1536|384|306.10|510.08|327.12|336.76|439.94|424.48|
|2|1|768|768|306.40|189.34|266.36|170.69|320.85|473.88|
|2|4|768|384|396.06|407.69|385.42|358.97|423.67|493.27|
|4|1|384|384|266.79|123.65|296.77|165.01|322.16|395.52|
|4|4|384|384|418.64|406.57|374.79|400.51|457.95|536.07|
|16|1|96|96|456.63|123.71|341.91|136.47|405.78|679.76|
|16|4|96|96|354.06|188.33|324.17|175.88|466.10|511.49|

Duplicate-heavy immutable windows benefit strongly; fresh or per-window distinct workloads may be slower. Exact query tuple equality only; no hash-only acceptance. No default, no release authorization. Machine-readable [summary](summary.json).
