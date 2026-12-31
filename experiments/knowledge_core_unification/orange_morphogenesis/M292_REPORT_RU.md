# M292 — active measurement timing with a fixed one-observation budget

Six actor-separated panels,618 actual held sequences. Current HKB recursive temporal model unchanged. Choose whether to observe actual next state after forecast step1 or after step2; scoring always uses forecast before acquired observation. Same one observation count, no future target enters schedule. CAL chooses simple threshold on initial prior/model forecast variation or static early/late; offline oracle only diagnostic.

| Policy | joint forecast MSE |
|---|---:|
| no observation |.045594|
| always early |.043219|
| always late |.042510|
| CAL static |.042757|
| CAL adaptive |.042777|
| offline future oracle |.040364|

One actual state measurement helps relative to no observation, but adaptive threshold is slightly worse than static late and CAL static (wins2/6). Do not enable learned timing by default. Early improves h2, late improves h3, trade-off task-dependent. Acquired measurement used only as query, not silently source admission. M294 separate true source model acquisition using one observed transition. [KIT](https://doi.org/10.1089/big.2016.0028).
