# V526 Actual native source signed-loss priority anchor comparison

Actual native GenesisSynapse and USNeuronPool physical event rasters and count/latency features. [(3709, 14400, 7945), (3719, 14400, 8003)] (seed, physical ticks, actual spikes). Class-incremental old/new halves; actual source train and official test split, no test selection. Source-only fixed budget TWO per old class: unsigned original score drift vs signed weighted centered target loss increase, with/without rank residual, exact ideal folded score parity against dense on original native rows. Negative benefit not treated as damage; observed matched sources all loss increases positive, no benefit filtering effect there. Actual original V249/V250 raster receipts verified. Hard anchor protects only selected source scores, not held-out generalization.

|Seed|Arm|Anchor rows|Old test correct|New test correct|Old train max score drift|Selected anchor error|
|---:|---|---:|---:|---:|---:|---:|
|3709|old_only|0|8/20|0/20|0|-|
|3709|append_unconstrained|0|1/20|9/20|2.39926|-|
|3709|joint_refit|0|6/20|6/20|0.372493|-|
|3709|anchor_1_per_class|10|1/20|8/20|2.28393|2.4282428492949926e-07|
|3709|anchor_2_per_class|20|8/20|4/20|1.25959|1.933267756437651e-07|
|3709|anchor_4_per_class|40|9/20|0/20|1.83152e-07|1.8315203566265925e-07|
|3709|anchor_all|40|9/20|0/20|1.83152e-07|1.8315203566265925e-07|
|3709|anchor_rank_2_per_class|20|4/20|3/20|1.06424|1.838222850950033e-07|
|3709|anchor_interference2|20|4/20|3/20|0.896711|1.920568483138041e-07|
|3709|anchor_interference_rank2|20|6/20|5/20|1.07588|2.7199466584582055e-07|
|3709|anchor_loss2|20|3/20|3/20|0.884627|2.8703216869985226e-07|
|3709|anchor_loss_rank2|20|3/20|1/20|0.897896|1.9584523247573316e-07|
|3719|old_only|0|12/20|0/20|0|-|
|3719|append_unconstrained|0|1/20|7/20|2.26839|-|
|3719|joint_refit|0|5/20|5/20|0.360093|-|
|3719|anchor_1_per_class|10|3/20|5/20|1.73912|1.1339679018007587e-07|
|3719|anchor_2_per_class|20|6/20|3/20|1.45539|2.221990002687635e-07|
|3719|anchor_4_per_class|40|8/20|1/20|1.81646e-07|1.8164636995943173e-07|
|3719|anchor_all|40|8/20|1/20|1.81646e-07|1.8164636995943173e-07|
|3719|anchor_rank_2_per_class|20|6/20|6/20|0.751988|2.4842153351772867e-07|
|3719|anchor_interference2|20|4/20|4/20|0.845347|1.2083917554084334e-07|
|3719|anchor_interference_rank2|20|5/20|4/20|0.778936|1.8908901298908543e-07|
|3719|anchor_loss2|20|4/20|4/20|0.845347|1.2083917554084334e-07|
|3719|anchor_loss_rank2|20|5/20|4/20|0.778936|1.8908901298908543e-07|

[MIR](https://proceedings.neurips.cc/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html) motivates signed loss rather than unsigned score change; independent exact ridge/constraint adaptation, not MIR gradient replay reproduction.

[Machine-readable evidence](summary.json). Research only; no main/default change.
