# V525 Actual native source signed-loss priority anchor comparison

Actual native GenesisSynapse and USNeuronPool physical event rasters and count/latency features. [(3697, 7200, 4233), (3701, 7200, 4151)] (seed, physical ticks, actual spikes). Class-incremental old/new halves; actual source train and official test split, no test selection. Source-only fixed budget TWO per old class: unsigned original score drift vs signed weighted centered target loss increase, with/without rank residual, exact ideal folded score parity against dense on original native rows. Negative benefit not treated as damage; observed matched sources all loss increases positive, no benefit filtering effect there. Actual original V249/V250 raster receipts verified. Hard anchor protects only selected source scores, not held-out generalization.

|Seed|Arm|Anchor rows|Old test correct|New test correct|Old train max score drift|Selected anchor error|
|---:|---|---:|---:|---:|---:|---:|
|3697|old_only|0|12/20|0/20|0|-|
|3697|append_unconstrained|0|0/20|12/20|1.62706|-|
|3697|joint_refit|0|10/20|7/20|0.0502857|-|
|3697|anchor_1_per_class|5|5/20|8/20|1.2552|3.552781255300452e-08|
|3697|anchor_2_per_class|10|7/20|7/20|1.72789|3.228378922526254e-08|
|3697|anchor_4_per_class|20|8/20|10/20|1.52062|4.3730248977524866e-08|
|3697|anchor_all|30|10/20|7/20|6.15005e-08|6.15004725895707e-08|
|3697|anchor_rank_2_per_class|10|8/20|11/20|1.52321|4.2431554742039523e-08|
|3697|anchor_interference2|10|8/20|7/20|1.06251|8.434703997750592e-08|
|3697|anchor_interference_rank2|10|5/20|8/20|1.12973|4.7607296535523425e-08|
|3697|anchor_loss2|10|8/20|7/20|1.06251|8.434703997750592e-08|
|3697|anchor_loss_rank2|10|6/20|8/20|1.15685|5.404604452863282e-08|
|3701|old_only|0|14/20|0/20|0|-|
|3701|append_unconstrained|0|1/20|8/20|1.24123|-|
|3701|joint_refit|0|7/20|4/20|0.0619124|-|
|3701|anchor_1_per_class|5|3/20|7/20|1.16587|3.8449522427042027e-08|
|3701|anchor_2_per_class|10|5/20|6/20|1.23417|3.9561288828204866e-08|
|3701|anchor_4_per_class|20|8/20|6/20|1.53336|6.163315237339706e-08|
|3701|anchor_all|30|7/20|4/20|1.16463e-07|1.1646346931293294e-07|
|3701|anchor_rank_2_per_class|10|6/20|7/20|1.05403|4.8761637408412106e-08|
|3701|anchor_interference2|10|4/20|8/20|1.09375|4.359400182507578e-08|
|3701|anchor_interference_rank2|10|5/20|7/20|0.992473|8.221268359143163e-08|
|3701|anchor_loss2|10|4/20|8/20|1.09375|4.359400182507578e-08|
|3701|anchor_loss_rank2|10|5/20|7/20|0.992473|8.221268359143163e-08|

[MIR](https://proceedings.neurips.cc/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html) motivates signed loss rather than unsigned score change; independent exact ridge/constraint adaptation, not MIR gradient replay reproduction.

[Machine-readable evidence](summary.json). Research only; no main/default change.
