# M111 — компактная защита полной области знания
После компиляции не требуется держать исходную матрицу TRAIN и
вспомогательные analytic span rows. Храним по ветви ортонормированные
строки Q, якорь w_A и нормы max||x||, max||x - x QᵀQ||. Сертификат:
|x Δw| ≤ ||x|| ||Q Δw|| + ||r|| ||Δw|| (с учётом отброшенных
численных направлений SVD). Это достаточная оценка для исходных
строк, не абсолютное доказательство для произвольных FP64 комбинаций.
Старый source pin при обновлении обязателен, stale отклоняется.
Внешний текущий pin должен поставлять authoritative owner; это
детаченный исследовательский компонент.

6 HAPT панелей, 12 сравнений chart и goal (256/512D). Все 12/12
компактных вариантов сохраняют old held spikes и Mesh точно.
На **каждом** тренировочном шаге фактический drift исходных
source/analytic rows не превышает сертификат; worst certificate
1.947e−6, actual drift <8e−7. Все 12 accepted weight-write counts
совпадают с M109 full source matrix; new held voltage MSE
практически равно (не обещаем bitwise θ). Память tensor backing
storage + scalar bounds ~3.82–5.26× меньше. CPU median step speed
0.70–1.43×, ускорение не установлено. Unit tests включают stale,
30 unseen linear combinations, prefix retention.

Связь с GPM: https://arxiv.org/abs/2103.09762. Отличие — аналитически
область текущего source chart, per-branch native conductance и явный
численный сертификат, не logits.
`M111_COMPACT_CHART_GUARD_RESULTS.json`; [HAPT](https://doi.org/10.24432/C54G7M).
