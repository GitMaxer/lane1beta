# P132 — проверка prerequisite настоящего native acquisition

P129/P131 дали условный причинный отклик от реального HKB
M, но на замороженных состояниях не воспроизвели gate.
Прежде чем учить новый маршрут, проверили stock native
local learning с независимым маленьким корпусом:
2 старые однотокенные ассоциации (4 промпта, 2 волны),
4 известных trend×warning сочетания, внешняя однотокенная
категория (8 промптов, 3 волны), независимые held формы.
Только существующий тренер, spiking+hippocampus, штатная
химическая модуляция, никакой прямой подмены scores.

**Native CPU, seed10481/10487.** 128 физических training
ticks +196 actual evaluation ticks на seed, всего
648 (256 training +392 evaluation). 64 обучающих target
positions на seed: 42/35 реальных SLL updates; 22/29
eventless. Applied readout delta ненулевые во всех волнах.
Полная native mesh vocabulary **50 257** в teacher
evaluation, точный owner/RNG restore каждой оценочной ветви.

| Свободная генерация (content + learned EOS) | 10481 | 10487 |
|---|---:|---:|
| Старые train до нового обучения | 0/4 | 0/4 |
| Старые held до | 0/2 | 0/2 |
| Новые train | 0/8 | 0/8 |
| Новые held | 0/8 | 0/8 |
| Старые train/held после | 0/6 | 0/6 |

Все свободные ответы **пустые**: 50/56 learned EOS
и 6/56 no_mesh_event (все 6 старых train/held
seed10487 до нового). Teacher-forced onset на новых
train/held 32/32 eventful, но 0/32 top1; rank целевого
токена 2–6, настоящий winner не целевой. После новых
волн old target ranks2–10. Это уже не просто отсутствие
учебного физического события: stock decoder learned EOS
досрочно подавляет acquisition content. Old acquisition
gate 0/2, retention после приобретения проверить нельзя,
new gate0/2. Обучение miniature и ограниченное, не
утверждаем, что полная тренировка не сможет научиться.

Приоритет: парное matched-time исследование native
кредитного баланса onset/content vs EOS, без запрета
EOS при inference (это бы замаскировало проблему),
изменяя только величину локального обучающего кредита
при том же физическом маршруте. Отдельно измерять
eventless, правильный первый токен, правильный последующий
EOS, общий масштаб реальных записей. Нет runtime/default,
не выкладываем обученные raw states.
