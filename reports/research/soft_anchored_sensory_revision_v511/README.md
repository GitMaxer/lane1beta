# V511 Actual native sensory retained-score anchor tradeoff

Actual native GenesisSynapse and USNeuronPool physical event rasters and count/latency features. [(3697, 7200, 4233), (3701, 7200, 4151)] (seed, physical ticks, actual spikes). Class-incremental old/new halves; actual source train and official test split, no test selection. Equal initial folded classifier, centered ridge; append-unconstrained new residual, joint refit original rows, hard source score constraints fixed per-class budgets, source-only pivoted residual rank2 equal budget. Matched original actual raster receipt V249/V250 verified. Soft actual source score penalty fixed mu=.1,1,10 and source-only total feature-energy scaling, no holdout tuning. Hard anchor protects selected source training scores, not held-out generalization; unselected source drift and independent heldout old/new metrics kept separately.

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
|3697|soft_all_0.1|30|9/20|9/20|0.302638|0.30263785969715384|
|3697|soft_all_1|30|10/20|7/20|0.0502857|0.05028571607884902|
|3697|soft_all_10|30|10/20|7/20|0.00541177|0.005411770058543652|
|3697|soft_all_energy_balance|30|9/20|7/20|0.0586051|0.058605112178873764|
|3701|old_only|0|14/20|0/20|0|-|
|3701|append_unconstrained|0|1/20|8/20|1.24123|-|
|3701|joint_refit|0|7/20|4/20|0.0619124|-|
|3701|anchor_1_per_class|5|3/20|7/20|1.16587|3.8449522427042027e-08|
|3701|anchor_2_per_class|10|5/20|6/20|1.23417|3.9561288828204866e-08|
|3701|anchor_4_per_class|20|8/20|6/20|1.53336|6.163315237339706e-08|
|3701|anchor_all|30|7/20|4/20|1.16463e-07|1.1646346931293294e-07|
|3701|anchor_rank_2_per_class|10|6/20|7/20|1.05403|4.8761637408412106e-08|
|3701|soft_all_0.1|30|8/20|8/20|0.282506|0.2825057473187156|
|3701|soft_all_1|30|7/20|4/20|0.0619124|0.06191241192385413|
|3701|soft_all_10|30|7/20|4/20|0.00717028|0.007170278884191222|
|3701|soft_all_energy_balance|30|7/20|4/20|0.0616707|0.061670656189510425|

[PMPh](https://www.sciengine.com/doi/10.3724/dra-202600102) motivates fixed-key constrained retrieval; native independent implementation.

[Machine-readable evidence](summary.json). Research only, no main/default change.
