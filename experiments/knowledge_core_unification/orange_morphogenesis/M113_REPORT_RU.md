# M113 — локальное обратное физическое обучение в защищенном null-space
Вместо медленной проекции каждого SGD шага измеренный физический
teacher branch voltage после первого такта преобразуем в raw drive:
n=(V+70)/(60(1-exp(-0.1))); u=atanh(C⁻¹n) для native cascade C.
Это обратная формула местной проводимости, не обратное чтение Mesh,
speech logits или целевых токенов. Пусть A=X(I-QᵀQ) для защищенного
аналитического old chart span. Решаем ridge
Δw=Aᵀ(AAᵀ+λI)⁻¹(u-Xw), только rich mask данного native branch.
Никаких изменений basal, cascade, soma; границы ±3, Cauchy
сертификат старого drive ≤2e−6. На фиксированной сетке λ/scale
выбираем по реальному TRAIN voltage; held не используется.
Сатурация tanh явно учитывается.

6 независимых реальных HAPT панелей, 22880 cortical-component ticks,
11644 local measurements. Все **18/18** held old spike и Mesh
trace точно неизменны. Новый held local voltage MSE (средние):
| binding | M111 protected SGD | inverse solve | wins |
|---|---:|---:|---:|
|raw|1.613|.527|5/6|
|chart|1.797|.593|5/6|
|goal|1.209|.637|6/6|

16/18 выигрышей. New spike Hamming .01034→.00413 raw,
.00884→.00451 chart, .00665→.00415 goal. Максимальный numerical
certificate 1.63e−6. Median credit wall time исходный/solve
3.32–3.54× (только detached component, не runtime/energy).
Есть проигрыш на raw seed107101 и chart86101; подбор по TRAIN
может переобучаться. M114 проверяет participant-disjoint TRAIN CAL
для ridge/scale, а не выбирает по held. M113 не является доказательством
осмысленной речи. Связь с OGD: https://proceedings.mlr.press/v108/farajtabar20a.html.
`M113_PROTECTED_SOLVE_RESULTS.json`.
