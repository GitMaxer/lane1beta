# V384 actual frozen source DHT window dispatch

Frozen timing-only source calibration V377, policy {'unique_ratio_cutoff': 0.375, 'minimum_batch_unique': 1}. New native owner seed4471 with 768 actual queries per arm, 1/2/4/8 copies independently shuffled across one or four genuine write-separated windows. 1753 initial owner ticks, 892 receiver ticks, 144 mutation clocks/48 stores. Exact query tuple validation and unique mapping once, pick scalar or bounded batch, scratch fallback exact. Every complete result agrees with full rebuild; every eighth actual query checked by independent scalar. No cache across mutation. Numeric scratch != RSS; no concurrency/ABA guarantee. Native stock approximate retrieval separately labeled. Actual timing variance and fresh query overhead can erase gain.

|Copies|Windows|Dispatch per window|Scalar delta ms|Scalar dedup ms|Batch dedup ms|Dispatch ms|Full rebuild ms|Stock approximate ms|
|---:|---:|---|---:|---:|---:|---:|---:|---:|
|1|1|batch|223.46|255.66|190.04|309.12|148.34|243.67|
|1|4|batch,batch,batch,batch|206.91|197.63|194.21|183.39|245.89|215.79|
|2|1|batch|173.75|143.16|123.27|121.32|135.54|231.90|
|2|4|batch,batch,batch,batch|246.58|233.96|231.53|232.14|275.82|242.47|
|4|1|scalar|164.04|86.29|86.73|86.74|148.34|270.18|
|4|4|batch,batch,batch,batch|229.76|197.69|182.20|184.03|229.67|199.83|
|8|1|scalar|201.49|75.25|79.31|77.57|157.92|215.39|
|8|4|batch,batch,batch,batch|202.06|141.54|145.46|136.17|274.54|221.52|

Machine-readable [summary](summary.json). Research-only; no main/default change or execution permission.
