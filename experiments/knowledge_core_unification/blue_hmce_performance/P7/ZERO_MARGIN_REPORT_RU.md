# G6 zero-relation: фактическая граница выбора между двумя освоенными badge

Дополнительная detached проверка **того же** замороженного v3 prefix 123,550,693 байт (SHA074ec9dc45a25f2cf0b50617d1ae213ac0d15197b389a1c558d2b134a218dff0). Только 8 пар opposite roles и 8 query contrasts с двумя самостоятельно квалифицированными разными скрытыми badge. Full native 50,257 FP32 score bytes и actual physical 516D read проверены по SHA и действительному argmax. Для пары A/B selectivity = (s_A−s_B на запросе A)+(s_B−s_A на запросе B), где знак последнего слагаемого уже соответствует правильному запросу B. Знак >0 означает изменение парной маржи в ожидаемом направлении, но не гарантирует оба правильных решения.

| Opposite role, median | Stock | Geometry | Sham |
|---|---:|---:|---:|
| Cue cosine |1|.93345|.93396|
| 516D read cosine |1|.98676|.98176|
| 516D read L2 |0|.32467|.37829|
| Selectivity |0|−.03866|+.01544|
| Pairs with selectivity >0 |0/8|3/8|4/8|
| Обе предпочтительные badge имеют верный знак |0/8|0/8|0/8|

Query contrasts: stock selectivity median0, geometry−.04965, sham−.02719; cue cosine geometry .99751, sham .99741, read cosine .99844/.99852. 0/8 обе правильные даже в ограниченной парной марже, не только при настоящем full-vocab argmax.

Это подтверждает отсутствие направленного переноса на данном seed: новая геометрия физически меняет read, но даже относительная оценка двух ранее освоенных значений не улучшается относительно source-orthogonal sham. Не измеряет направление обучения W; no training in zero-relation. Отдельная дополнительная диагностика, исходные frozen audit скрипты не редактировались.

Reproduce: `python3 zero_margin_audit.py RETRY.jsonl zero_all_prefix_summary.json --out zero_margin_result.json`.
