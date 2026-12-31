# M51 — амплитудно-кодированный физический rich field
Wave16 6358798, реальный HAPT [источник](https://doi.org/10.24432/C54G7M) CC BY4.0. Сохраняем неизменный 64D prefix, а rich field получает gain 0.75·min(||M||/q90,1), q90 только по настоящему raw physical TRAIN учителю. Вместо единичной нормы сохраняется измеримая относительная величина эффекта, максимальный norm budget одинаков, но средний вход отличается. 8 пар normalized/amplitude (4 старых панели M49 stock +4 новых normalized; 8 amplitude), 12 новых физ. панелей 42480 cortical/16228 local branch ticks; 194 принятых held в 8 amplitude панелях,0 неверных маршрутов.
|метрика bound (8 paired)|normalized|amplitude|улучшение|
|---|---:|---:|---:|
|local voltage MSE|1.18553|.85877|8/8|
|spike Hamming|.019016|.013954|8/8|
|Mesh MSE|.0009863|.0006503|8/8|
|contrast spike MSE|.037771|.027310|8/8|
|contrast Mesh MSE|.0019655|.0012631|8/8|

Flat voltage .75487 (лучше bound), spike .014776 и Mesh .00078984 (хуже bound); bound превосходит flat по событиям и обеим contrast метрикам 5/8 против2/8 normal. Однако **между режимами изменён также физический сигнал учителя и уменьшился средний квадрат входа**: bound .75974, flat .74702, teacher .77476, sham .75974 (normalized 1). Поэтому пока нельзя приписать улучшение именно сохранению амплитуды, а не менее интенсивному сигналу/инвариантности; опыт с одним фиксированным амплитудным учителем и matched shuffle/constant контролями необходим. Aligned sham совпадает по событиям/Mesh точно, не доказательство intrinsic semantic superiority. Unit test fixed prefix/norm/cap/sign OK. JSON M51_SENSOR_AMPLITUDE_RESULTS.json.
