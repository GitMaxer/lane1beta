# V512 Actual native sensory retained-score anchor tradeoff

Actual native GenesisSynapse and USNeuronPool physical event rasters and count/latency features. [(3709, 14400, 7945), (3719, 14400, 8003)] (seed, physical ticks, actual spikes). Class-incremental old/new halves; actual source train and official test split, no test selection. Equal initial folded classifier, centered ridge; append-unconstrained new residual, joint refit original rows, hard source score constraints fixed per-class budgets, source-only pivoted residual rank2 equal budget. Matched original actual raster receipt V249/V250 verified. Soft actual source score penalty fixed mu=.1,1,10 and source-only total feature-energy scaling, no holdout tuning. Hard anchor protects selected source training scores, not held-out generalization; unselected source drift and independent heldout old/new metrics kept separately.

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
|3709|soft_all_0.1|40|1/20|9/20|0.767085|0.7670854443952757|
|3709|soft_all_1|40|6/20|6/20|0.372493|0.37249278781496264|
|3709|soft_all_10|40|9/20|0/20|0.131109|0.13110872048967748|
|3709|soft_all_energy_balance|40|6/20|6/20|0.341378|0.3413777835405647|
|3719|old_only|0|12/20|0/20|0|-|
|3719|append_unconstrained|0|1/20|7/20|2.26839|-|
|3719|joint_refit|0|5/20|5/20|0.360093|-|
|3719|anchor_1_per_class|10|3/20|5/20|1.73912|1.1339679018007587e-07|
|3719|anchor_2_per_class|20|6/20|3/20|1.45539|2.221990002687635e-07|
|3719|anchor_4_per_class|40|8/20|1/20|1.81646e-07|1.8164636995943173e-07|
|3719|anchor_all|40|8/20|1/20|1.81646e-07|1.8164636995943173e-07|
|3719|anchor_rank_2_per_class|20|6/20|6/20|0.751988|2.4842153351772867e-07|
|3719|soft_all_0.1|40|1/20|7/20|0.82701|0.8270096742272238|
|3719|soft_all_1|40|5/20|5/20|0.360093|0.3600925089477716|
|3719|soft_all_10|40|8/20|2/20|0.0949146|0.09491458766915756|
|3719|soft_all_energy_balance|40|6/20|4/20|0.331486|0.33148581917636805|

[PMPh](https://www.sciengine.com/doi/10.3724/dra-202600102) motivates fixed-key constrained retrieval; native independent implementation.

[Machine-readable evidence](summary.json). Research only, no main/default change.
