# V396 actual frozen source DHT window dispatch

Frozen timing-only source calibration V377, policy {'unique_ratio_cutoff': 0.375, 'minimum_batch_unique': 1}. New native owner seed4471 with 768 actual queries per arm, 1/2/4/8 copies independently shuffled across one or four genuine write-separated windows. 1753 initial owner ticks, 892 receiver ticks, 144 mutation clocks/48 stores. Exact query tuple validation and unique mapping once, pick scalar or bounded batch, scratch fallback exact. Every complete result agrees with full rebuild; every eighth actual query checked by independent scalar. No cache across mutation. Numeric scratch != RSS; no concurrency/ABA guarantee. Native stock approximate retrieval separately labeled. Actual timing variance and fresh query overhead can erase gain.

|Copies|Windows|Dispatch per window|Scalar delta ms|Scalar dedup ms|Batch dedup ms|Dispatch ms|Full rebuild ms|Stock approximate ms|
|---:|---:|---|---:|---:|---:|---:|---:|---:|
|1|1|batch|212.89|165.05|197.13|267.47|187.51|343.61|
|1|4|batch,batch,batch,batch|242.87|282.57|257.58|256.43|377.68|318.63|
|2|1|batch|258.28|187.41|174.79|170.68|233.03|366.95|
|2|4|batch,batch,batch,batch|284.96|311.41|290.99|276.71|405.93|336.97|
|4|1|scalar|236.18|98.47|113.12|122.90|201.08|330.99|
|4|4|batch,batch,batch,batch|285.37|257.15|244.42|230.76|333.52|287.85|
|8|1|scalar|197.69|111.64|114.86|103.12|223.07|339.46|
|8|4|batch,batch,batch,batch|239.89|172.08|157.93|172.32|347.39|279.93|
Exact current main 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f; untracked research probes only.

Machine-readable [summary](summary.json). Research-only; no main/default change or execution permission.
