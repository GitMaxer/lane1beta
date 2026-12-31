# M244 — обучение локального физического receiver измеренным будущим

Три отдельных native Flat 2×128 217101/111/121, по 48 FIT (не более2 наблюдений участника), 5 held actor-distinct (без выбора будущего) на панель. M239 actor-crossfit predicted physical field; teacher — измеренное позднее 47D состояние, изометрически 256D через такую же исходную расширенную физическую дендритную систему. **Никаких языковых меток, ответов или readout objective**. Обучение detached native ветвей только локальной ошибкой фактически измеренного первого branch voltage, 1152 обновлений EACH true predicted, equal-power source-mispair, Gram-preserving rotated. Исходные 64D веса и alpha сохранены. Затем frozen native weights, общий zero-rich 16tick prefix, actual held source field; 32 native ticks, exact restore/replay, teacher future только offline. Итого 10 836 local branch evaluations, 5088 native physical +192 warm ticks.

| Mode | Held локальная voltage MSE | Native branch MSE | Mesh MSE | spike hamming |
|---|---:|---:|---:|---:|
| Untrained |.31785|1.01731|.00081550|.00274251|
| Learned true |.30392|.96666|.00042530|.00140788|
| Equal-power mispaired learned |.48824|1.48900|.00042775|.00145671|
| Gram rotated learned |.46664|1.44615|.00004494|.00031738|
| Zero field on learned receiver |—|1.04650|.00041409|.00134277|

Локальная held voltage -4,4%, branch -5,0% vs untrained; branch true лучше untrained в 2/3 отдельных организмов и обоих matched learned shams в 3/3. Спайки реально меняются relative zero 10/15, teacher 10/15. Однако matched Gram sham значительно лучше по Mesh/spike, zero также немного лучше true в этих метриках в среднем; 217101 zero лучше true по branch. Следовательно, локальное обучение даёт умеренное улучшение физической ветви, **не** доказательство уникальной семантической или общесистемной пользы. Для следующего независимого теста M248 — analytic inverse local physics credit, CAL выбирает ridge/gain только по действительным локальным измерениям вне FIT актёров; иметь SGD, untrained и same-source-matched сравнения. Не вводить в production. [KIT source](https://doi.org/10.1089/big.2016.0028).
