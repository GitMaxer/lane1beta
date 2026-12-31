# M120 — структурный FP64 chart span: контроль численного псевдоранга
M118 показал насыщение ранга. Чтобы проверить, не вызвано ли оно
FP32 roundoff при добавлении фактических TRAIN rows, строим базис
только из аналитических mean/alpha в FP64. Сертификат учитывает
округлённые реальные rows как residual; actual drift всё ещё ограничен.
Unit test подтверждает ранг ≤5 для известного rank5 chart и
сертификат на всех actual source rows.

Полная повторная проверка четырёх WISDM панелей (18 domains, 6 waves;
36864 physical component ticks, 20616 local measurements).
360/360 old domain digests exact. Свободные slots совпадают
с M118 во всех 48 wave comparisons кроме bound seed118111 wave2:
333→337. Saturation и дальнейшие нулевые writes не изменились.
Raw held V практически точно повторяет M118, bound не улучшен
(на 118111 later wave даже чуть хуже).
Следовательно это **реальная геометрическая насыщенность**, а не
артефакт numerical pseudo-rank. FP64 structural basis имеет
строгий контракт, но не создаёт новую ёмкость. M121 с независимым
CAL adaptive output rank даёт реальное сокращение, особенно 512D.
`M120_STRUCTURAL_CAPACITY_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
