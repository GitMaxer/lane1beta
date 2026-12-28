# V527 Actual native source signed-loss priority anchor comparison

Actual native GenesisSynapse and USNeuronPool physical event rasters and count/latency features. [(5101, 7200, 4241)] (seed, physical ticks, actual spikes). Class-incremental old/new halves; actual source train and official test split, no test selection. Source-only fixed budget TWO per old class: unsigned original score drift vs signed weighted centered target loss increase, with/without rank residual, exact ideal folded score parity against dense on original native rows. Negative benefit not treated as damage; observed matched sources all loss increases positive, no benefit filtering effect there. Independent actual source receipts V399/V400, new native raster acquisition; fixed policy. Hard anchor protects only selected source scores, not held-out generalization.

|Seed|Arm|Anchor rows|Old test correct|New test correct|Old train max score drift|Selected anchor error|
|---:|---|---:|---:|---:|---:|---:|
|5101|old_only|0|11/20|0/20|0|-|
|5101|append_unconstrained|0|1/20|14/20|1.47373|-|
|5101|joint_refit|0|8/20|8/20|0.0610567|-|
|5101|anchor_1_per_class|5|4/20|11/20|1.25279|3.985511817794496e-08|
|5101|anchor_2_per_class|10|6/20|9/20|1.23412|4.789507396241177e-08|
|5101|anchor_4_per_class|20|9/20|11/20|1.12426|6.942051830605145e-08|
|5101|anchor_all|30|8/20|7/20|7.16816e-08|7.168162727277938e-08|
|5101|anchor_rank_2_per_class|10|5/20|12/20|1.12|5.6092450739786415e-08|
|5101|anchor_interference2|10|5/20|11/20|1.20395|6.628159773813813e-08|
|5101|anchor_interference_rank2|10|5/20|12/20|1.42694|3.272987192382004e-08|
|5101|anchor_loss2|10|5/20|11/20|1.20395|6.628159773813813e-08|
|5101|anchor_loss_rank2|10|7/20|11/20|1.04289|4.621224000689317e-08|

[MIR](https://proceedings.neurips.cc/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html) motivates signed loss rather than unsigned score change; independent exact ridge/constraint adaptation, not MIR gradient replay reproduction.

[Machine-readable evidence](summary.json). Research only; no main/default change.
