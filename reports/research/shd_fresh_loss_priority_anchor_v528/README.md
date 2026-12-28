# V528 Actual native source signed-loss priority anchor comparison

Actual native GenesisSynapse and USNeuronPool physical event rasters and count/latency features. [(5107, 14400, 8110)] (seed, physical ticks, actual spikes). Class-incremental old/new halves; actual source train and official test split, no test selection. Source-only fixed budget TWO per old class: unsigned original score drift vs signed weighted centered target loss increase, with/without rank residual, exact ideal folded score parity against dense on original native rows. Negative benefit not treated as damage; observed matched sources all loss increases positive, no benefit filtering effect there. Independent actual source receipts V399/V400, new native raster acquisition; fixed policy. Hard anchor protects only selected source scores, not held-out generalization.

|Seed|Arm|Anchor rows|Old test correct|New test correct|Old train max score drift|Selected anchor error|
|---:|---|---:|---:|---:|---:|---:|
|5107|old_only|0|5/20|0/20|0|-|
|5107|append_unconstrained|0|0/20|8/20|1.99458|-|
|5107|joint_refit|0|2/20|4/20|0.335571|-|
|5107|anchor_1_per_class|10|2/20|5/20|2.22067|1.9324436815321144e-07|
|5107|anchor_2_per_class|20|2/20|3/20|1.24775|1.6792720686914508e-07|
|5107|anchor_4_per_class|40|5/20|4/20|2.81559e-07|2.81559128456621e-07|
|5107|anchor_all|40|5/20|4/20|2.81559e-07|2.81559128456621e-07|
|5107|anchor_rank_2_per_class|20|2/20|3/20|1.06043|2.0495551256161093e-07|
|5107|anchor_interference2|20|1/20|3/20|0.7179|1.2510896452155862e-07|
|5107|anchor_interference_rank2|20|3/20|4/20|0.56339|1.9604489562285998e-07|
|5107|anchor_loss2|20|1/20|3/20|0.7179|1.2510896452155862e-07|
|5107|anchor_loss_rank2|20|3/20|4/20|0.56339|1.9604489562285998e-07|

[MIR](https://proceedings.neurips.cc/paper/2019/hash/15825aee15eb335cc13f9b559f166ee8-Abstract.html) motivates signed loss rather than unsigned score change; independent exact ridge/constraint adaptation, not MIR gradient replay reproduction.

[Machine-readable evidence](summary.json). Research only; no main/default change.
