# M109 — аналитическая защита целой области M

M101/103 защищали конечную выборку старых источников. Новый независимый
seed107101 обнаружил, что сохранение TRAIN drive не гарантирует
сохранение всего старого chart. Из модели M81:
`M(b) = mean + ((b-mu) @ basis.T) @ alpha`.
Все значения M независимо от нового измеренного b лежат в
`span(mean, rows(alpha))`. Обратимая context isometry P_c переводит
это в точный образ подпространства. Native rich normalization/amplitude
скалярная, маска каждой физической ветви линейно ограничивает
координаты; 64D basal prefix frozen. Поэтому вместо защиты только
конечных старых TRAIN rows проецируем новый local credit против
аналитического span всех old source charts и фактических старых
наблюдений. Это проверяемая модель, не assertion о биологии.

6 независимых реальных HAPT панелей (включая failure107101),
22880 cortical-component ticks, 11785 local branch ticks. Сравнение:
| arm | new null energy | new V after | old V after | exact old spikes+Mesh |
|---|---:|---:|---:|---:|
| raw empirical | .037 | 1.496 | .649 | 6/6 |
| raw analytic | .014 | 1.612 | .649 | 6/6 |
| chart empirical | .799 | 1.531 | .704 | 5/6 |
| chart analytic | .569 | 1.797 | .702 | 6/6 |
| goal empirical | .808 | .909 | .943 | 5/6 |
| goal analytic | .596 | 1.209 | .943 | 6/6 |

На seed107101 chart и goal empirical теряли старую held trace,
обе analytic формы восстановили точное совпадение spikes и Mesh
при явном новом обучении; source-old max drive 8.52e−7/9.08e−7
во всех панелях. Средняя goal analytic new null energy .596 (у raw
analytic .014); new voltage MSE 7.337→1.209; exact old trajectory 6/6.
Однако chart analytic V после B хуже raw, goal analytic old V хуже raw,
и для новых независимых held неизвестна универсальная точность при
FP roundoff / более сложной модели. Увеличение ранга защиты уменьшает
пластическую ёмкость (около 16–24 directions/branch вместо 5–13).
Не выбираем binding default только по этим данным. Следующий шаг —
source-bound whole-chart guard в полном Flat, проверка capacity
при большем числе областей и контролируемое расширение M.
`M109_CHART_SPAN_RESULTS.json`; [HAPT](https://doi.org/10.24432/C54G7M),
[OGD](https://proceedings.mlr.press/v108/farajtabar20a.html).
