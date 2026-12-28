# V517 Actual native sensory retained-score anchor tradeoff

Actual native GenesisSynapse and USNeuronPool physical event rasters and count/latency features. [(5107, 14400, 8110)] (seed, physical ticks, actual spikes). Class-incremental old/new halves; actual source train and official test split, no test selection. Equal initial folded classifier, centered ridge; append-unconstrained new residual, joint refit original rows, hard source score constraints fixed per-class budgets, source-only pivoted residual rank2 equal budget. Independent recordings from V399/V400 disjoint inventory, fixed policy; newly acquired native raster receipts stored, not reused from other dynamics. Soft actual source score penalty fixed mu=.1,1,10 and source-only total feature-energy scaling, no holdout tuning.  Exact detached main 5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f; actual source receipts and group decisions identical to branch V513/V514, zero tracked diff.Hard anchor protects selected source training scores, not held-out generalization; unselected source drift and independent heldout old/new metrics kept separately.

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
|5107|soft_all_0.1|40|0/20|7/20|0.724134|0.724133739519434|
|5107|soft_all_1|40|2/20|4/20|0.335571|0.33557053485861377|
|5107|soft_all_10|40|4/20|3/20|0.0991113|0.09911125954372002|
|5107|soft_all_energy_balance|40|2/20|4/20|0.323573|0.32357316876847975|

[PMPh](https://www.sciengine.com/doi/10.3724/dra-202600102) motivates fixed-key constrained retrieval; native independent implementation.

[Machine-readable evidence](summary.json). Research only, no main/default change.
