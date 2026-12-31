# M122 — общий learned physical atlas, context binding только остатка
Исходный полный signed binding разрушает перенос в 18-domain WISDM.
Учимся общему ортонормированному базису по source FIT-предсказаниям
**только первых трех доменов**, замораживаем его перед будущими
волнами, amplitude-scale только first-wave TRAIN. Shared prefix
(95% или 99.9% FIT uncentered energy) untouched; private complement
переставляется/меняет знаки по source context. Размерность, норма,
inversion exact с FP64 tolerance. Контроли raw, full binding,
atlas без binding и случайный shared-coordinate prefix равного rank.
Три независимых панели, 76032 physical component ticks,
42168 local measurements. Все старые physical digests exact
810/810 (135/135 на метод).
| mode | mean new held V MSE | late waves3–5 |
|---|---:|---:|
|raw|1.075|1.603|
|full binding|8.854|12.573|
|random-coordinate shared|8.022|13.241|
|atlas unbound|1.489|2.121|
|atlas95|2.087|2.794|
|atlas999|2.408|3.499|

Shared spectral rank 2–4 (95%) / 6–14 (99.9%). Atlas95 сильно
смягчает penalty full binding (4.2× average), совпадение rank
случайной coordinate split не объясняет эффект, но raw остаётся
лучшим. 512D free slots перед последней волной увеличились
от 29 до71 / от2 до12 при atlas95, однако концентрация shared
energy в немногих физических координатах ухудшает первый fit.
M126 исследует conjugate isometry QᵀP_cQ: сохраняет локальную
shared геометрию в исходных распределенных координатах. 
Никакого автоматического semantic discovery или food/activity
answer claim: chart source domains externally witnessed.
`M122_SHARED_ATLAS_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
