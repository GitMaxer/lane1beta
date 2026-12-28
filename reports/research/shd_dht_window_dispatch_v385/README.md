# V385 actual frozen source DHT window dispatch

Frozen timing-only source calibration V377, policy {'unique_ratio_cutoff': 0.375, 'minimum_batch_unique': 1}. New native owner seed4471 with 768 actual queries per arm, 1/2/4/8 copies independently shuffled across one or four genuine write-separated windows. 2410 initial owner ticks, 1213 receiver ticks, 144 mutation clocks/48 stores. Exact query tuple validation and unique mapping once, pick scalar or bounded batch, scratch fallback exact. Every complete result agrees with full rebuild; every eighth actual query checked by independent scalar. No cache across mutation. Numeric scratch != RSS; no concurrency/ABA guarantee. Native stock approximate retrieval separately labeled. Actual timing variance and fresh query overhead can erase gain.

|Copies|Windows|Dispatch per window|Scalar delta ms|Scalar dedup ms|Batch dedup ms|Dispatch ms|Full rebuild ms|Stock approximate ms|
|---:|---:|---|---:|---:|---:|---:|---:|---:|
|1|1|batch|250.89|295.51|211.99|245.09|208.54|261.76|
|1|4|batch,batch,batch,batch|184.95|189.13|200.73|197.37|247.51|216.07|
|2|1|batch|200.87|175.43|145.95|148.20|143.23|196.99|
|2|4|batch,batch,batch,batch|206.27|189.15|176.88|197.47|237.87|233.72|
|4|1|scalar|190.09|97.69|96.48|108.04|225.94|237.84|
|4|4|batch,batch,batch,batch|182.60|158.56|150.64|161.70|230.65|208.17|
|8|1|scalar|188.94|70.62|76.17|71.99|139.63|185.80|
|8|4|batch,batch,batch,batch|230.35|130.78|138.65|137.59|246.40|333.87|

Machine-readable [summary](summary.json). Research-only; no main/default change or execution permission.
