# M301 — локальная медленная физиологическая conductance trace

Три свежих Flat, 9 HELD actor, 8832 физических тиков +192 warm, 9/9 exact replay. Никакой M field/query/label в trace: только реальное приращение локальной membrane voltage, `T←exp(−dt/64)T+ΔV/60`, ограничение ±.5. В 4-tick pulse временная conductance stock input `1+.5 tanh(4T)` и нормализация Frobenius norm; исходный weight tensor восстановлен каждый tick. Три строгих control: none, branch-permuted trace, reset; baseline encoding/32tick delay и состояние на границе во всех режимах одинаковы. Исследовательский wrapper, не native package.

| Arm | Probe own/opposite/wrong branch MSE | strict both /9 | Pulse+tail both /9 |
|---|---|---:|---:|
| None | .0011853/.0012134/.0016226 |1|0|
| Local | .0011868/.0012162/.0016254 |2|1|
| Permute | .0011898/.0012179/.0016385 |0|0|
| Reset | .0011854/.0012135/.0016226 |1|0|

Локальная trace повышает strict separation только на один случай, mean branch error чуть хуже none, spike distinction не отличается ни в одном режиме (probe teacher4, actual3, верны3, false0; both teacher5 actual4, верны4). Не подтверждает устойчивую латентную память/unique spike benefit и не оправдывает default. Unit: bound, equal Frobenius, immutable base, decay, permutation, foreign. Источники [Wolff](https://doi.org/10.1038/nn.4546), [Mongillo](https://doi.org/10.1126/science.1150769), [KIT](https://doi.org/10.1089/big.2016.0028).
