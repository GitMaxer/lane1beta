# M114 — независимая participant-CAL для локального ridge
M113 выбирает λ/scale по fit voltage. Теперь каждый fold держит
одного admitted TRAIN участника целиком вне fit и измеряет его
физическую voltage; включен zero-step baseline. Выбираем только по
leave-one-group-out CAL, затем refit на всех TRAIN B, fail-closed
anchor и bound. HELD не выбирает параметры.

8 независимых HAPT панелей, 45600 physical component ticks,
22886 local measurements, включая 2 новых split. **24/24**
held-old spike/Mesh exact для grouped solve, также 24/24 train-only
solve и SGD. New local voltage MSE:
| binding | SGD | train solve | grouped solve |
|---|---:|---:|---:|
|raw|1.436|.529|.588|
|chart|2.024|.566|.687|
|goal|1.936|.588|.589|

Grouped исправил overfit chart86101 (.991→.456 против SGD .474),
но aggregate train solve лучше; grouped CAL отказался от шага на
raw114101, а chart114101 снизил качество по сравнению с train solve.
Это не универсальная победа CAL. Оба независимых теста лучше SGD
в среднем при точной старой трассе. Median credit times ~.064–.078s
SGD, .020–.021s train solve, .037–.039s grouped (компонент, CPU).
Никакого выбора метода по held для runtime.
`M114_GROUPED_SOLVE_RESULTS.json`; [HAPT](https://doi.org/10.24432/C54G7M).
