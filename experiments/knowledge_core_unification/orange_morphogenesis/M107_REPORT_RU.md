# M107 — partial/shared и compositional HDC binding

Проверяем, можно ли сохранять общую часть семантической геометрии
и добавлять context separation только на private долю координат.
Выбор индексов фиксирован до данных; 25/50/75% chart-specific
signed permutation, либо композиция независимых state-role и
goal-role изометрий на 50/100%. Все изометрии обратимы, размерность
и физические слоты неизменны. Источник концепции частичного
сохранения сходства: [recursive HDC binding](https://arxiv.org/abs/2201.11691).
Тот же hard-old branch guard, включая два новых независимых split.

6/6 квалифицированных панелей, 26400 actual cortical-component ticks,
13715 local branch ticks; среднее по панелям (не выбранный default):
| arm | new null energy | new V before | new V after | old V after | old spikes exact | old Mesh exact |
|---|---:|---:|---:|---:|---:|---:|
| raw | .037 | 1.686 | 1.496 | .649 | 6/6 | 6/6 |
| chart100 | .799 | 8.671 | 1.531 | .704 | 5/6 | 5/6 |
| hybrid25 | .278 | 1.837 | 1.121 | .783 | 3/6 | 4/6 |
| hybrid50 | .517 | 4.540 | 1.397 | .825 | 5/6 | 5/6 |
| hybrid75 | .748 | 6.397 | 1.471 | .791 | 4/6 | 4/6 |
| composed100 | .808 | 7.927 | 1.102 | 1.230 | 4/6 | 4/6 |
| composed50 | .528 | 3.167 | 1.099 | .872 | 4/6 | 4/6 |

Положительный частичный результат: 25% изометрия сохраняет большую
часть zero-shot M transfer, а композиция 50% даёт компромисс. Но
на новом seed107101 **ни одна контекстная изометрия не сохранила
старый held spike trace**, raw сохранил. Следовательно M103 4/4
недостаточно для universal retention. Это важная граница: конечные
old TRAIN samples не покрывают весь старый chart. Не подбираем
долю на held. Следующий M109 защищает аналитически span(mean, alpha)
всего старого source chart, а не только отдельные наблюдения.

`M107_HYBRID_BINDING_RESULTS.json`; [HAPT](https://doi.org/10.24432/C54G7M).
