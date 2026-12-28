# V378 actual exact scalar/batched query dedup crossover

Fixed1536 actual queries per arm, 1,2,4,16 uses of the same distinct real receiver codes, one immutable or four native write-separated windows. Unique total vs within-window unique count distinguished. Neither scalar nor batched dedup caches across writes. Actual initial 2410 owner ticks and 2430 independent receiver ticks, 144 actual mutation ticks, 48 stores/capacity evictions. Every complete scored result agrees with full rebuild; every eighth checked against independent scalar native similarity. Stock approximate retrieval separately labeled. Inclusive local CPU setup+refresh+read time; no concurrent lock or ABA; numerical scratch budget not process RSS.

|Copies|Windows|Unique codes total|Unique codes first window|Delta ms|Scalar dedup ms|Batched ms|Batch dedup ms|Full rebuild ms|Stock approximate ms|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|1|1536|1536|277.24|299.74|274.62|397.32|380.70|412.91|
|1|4|1536|384|293.10|324.40|300.72|294.67|484.75|448.99|
|2|1|768|768|325.63|220.94|291.25|177.82|263.58|439.78|
|2|4|768|384|402.45|400.42|357.26|352.47|530.67|475.36|
|4|1|384|384|282.31|222.06|273.05|115.48|249.82|489.80|
|4|4|384|384|386.05|346.21|317.10|337.42|434.43|555.66|
|16|1|96|96|310.36|104.80|314.97|83.89|333.73|663.58|
|16|4|96|96|415.11|201.70|365.06|199.99|471.43|575.23|

Duplicate-heavy immutable windows benefit strongly; fresh or per-window distinct workloads may be slower. Exact query tuple equality only; no hash-only acceptance. No default, no release authorization. Machine-readable [summary](summary.json).
