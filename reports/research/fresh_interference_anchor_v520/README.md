# V520 Actual native sensory retained-score anchor tradeoff

Actual native GenesisSynapse and USNeuronPool physical event rasters and count/latency features. [(5101, 7200, 4241)] (seed, physical ticks, actual spikes). Class-incremental old/new halves; actual source train and official test split, no test selection. Equal initial folded classifier, centered ridge; append-unconstrained new residual, joint refit original rows, hard source score constraints fixed per-class budgets, source-only pivoted residual rank2 equal budget. Independent recordings from V399/V400 disjoint inventory, fixed policy; newly acquired native raster receipts stored, not reused from other dynamics.  Source-only predicted unconstrained score drift ||r Delta||, with and without normalized pivot residual rank contribution, fixed exactly two anchors per old class. Equal budgets, no test selection. Hard anchor protects selected source training scores, not held-out generalization; unselected source drift and independent heldout old/new metrics kept separately.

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

[PMPh](https://www.sciengine.com/doi/10.3724/dra-202600102) motivates fixed-key constrained retrieval; native independent implementation.

[Machine-readable evidence](summary.json). Research only, no main/default change.
