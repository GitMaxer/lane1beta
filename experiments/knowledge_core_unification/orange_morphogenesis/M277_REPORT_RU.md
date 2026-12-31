# M277 — source exposure dwell recovers numeric rank, not source-specific semantics

Same seed, source data, dense chart and existing full native window as M276. Fixed16 actual source-exposure ticks before each train and diagnostic query, learning disabled during exposure; same exposure for all controls; no teacher/future cue. 273 native updates,3312 true native training ticks vs M276 282/1392. Actual event-derived features now have substantive distinctness: rank11 vs0, mean L2 actual−prior .2581, wrong .4786, zero .2329. Yet actor-out FIT/held diagnostic:

| Feature | FIT CV correct / available | HELD correct/available | rank |
|---|---:|---:|---:|
| Actual |13/24|3/8|11|
| Prior only |8/23|4/8|5|
| Wrong physical residual |11/21|5/8|11|
| Actual minus prior |11/23|5/8|11|
| Wrong minus prior |12/20|5/8|10|
| Zero |0/0|0/0|0|

Native observable source exposure can recover physical feature variation (no longer rank0) but no robust advantage for correct source over matched wrong residual: actual held3/8 < wrong5/8, differential5/8 ties. Actual-trained probe on wrong field4/8. One organism, no free output tested in this phase; do not enable fixed dwell globally or assert semantic learning. Existing time integration altered both training and evaluation and realized physical tick budget. Need selective source-supported event representation, not just more ticks. [KIT](https://doi.org/10.1089/big.2016.0028).
