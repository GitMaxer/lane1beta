# Wave18F — адаптивная общая Θ, контекстно-локальная M

24 панели, шесть seed, 29 952 фактических HKB source записей, 3456 независимых held скрытых факторов. Синтетически порождённые наблюдения, 0 native ticks. Одно canonical ExperienceCore, три реальные HKB location, source-disjoint FIT/TUNE/GUARD/HELD. Общая топология выбирается по сумме within-context FIT, не по смешанной статистике. Для каждого локального фактора независимый TUNE выбирает pooled/local/fixed shrink 16; источник не переписывается, вероятности только predictive. GUARD требует превышения local independent и консервативной неуступчивости сильнейшему baseline. Unknown, unsupported local stratum и stale owner — refusal. Контроль переставляет контекстную модель при **том же явном local-support mask**.

| Мир | Adaptive diagnostic exact | Local shared Θ | Pooled shared Θ | Adaptive NLL | Local NLL | Pooled NLL | Прошли строгий GUARD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Общая закономерность | 737/864 | 735 | 737 | 457.60 | 509.98 | 452.10 | 12/18 |
| Разные законы по контексту | 735/864 | 735 | 256 | 441.20 | 509.98 | 987.83 | 3/18 |
| Частично общий закон | 737/864 | 735 | 499 | 456.63 | 509.98 | 730.61 | 6/18 |
| Нулевая связь | 301/864 | 292 | 295 | 954.67 | 958.25 | 952.02 | 0/18 |

На shift/partial правильное контекстное связывание даёт намного лучшую вероятностную геометрию, чем pooled (и context sham). **НО** local shared Θ имеет практически ту же дискретную точность; калибровка adaptive очень консервативна: только 3/18 shift, 6/18 partial. Нет права на promotion. Отдельно проверяется predictive evidence mixture на свежих seed, без ослабления guard; 3+2 unit tests. Это не доказательство native organism acquisition.
