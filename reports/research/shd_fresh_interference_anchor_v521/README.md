# V521 Actual native sensory retained-score anchor tradeoff

Actual native GenesisSynapse and USNeuronPool physical event rasters and count/latency features. [(5107, 14400, 8110)] (seed, physical ticks, actual spikes). Class-incremental old/new halves; actual source train and official test split, no test selection. Equal initial folded classifier, centered ridge; append-unconstrained new residual, joint refit original rows, hard source score constraints fixed per-class budgets, source-only pivoted residual rank2 equal budget. Independent recordings from V399/V400 disjoint inventory, fixed policy; newly acquired native raster receipts stored, not reused from other dynamics.  Source-only predicted unconstrained score drift ||r Delta||, with and without normalized pivot residual rank contribution, fixed exactly two anchors per old class. Equal budgets, no test selection. Hard anchor protects selected source training scores, not held-out generalization; unselected source drift and independent heldout old/new metrics kept separately.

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

[PMPh](https://www.sciengine.com/doi/10.3724/dra-202600102) motivates fixed-key constrained retrieval; native independent implementation.

[Machine-readable evidence](summary.json). Research only, no main/default change.
