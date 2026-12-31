# M169 — balanced-аудит контекстного смысла, защита от source-distribution shift

Тот же WiC CC-BY-NC-4.0, только noncommercial research, target lemma disjoint CAL/HELD. Подмножество без точного OEWN example оказалось несбалансированным (majority .7143), поэтому прежние .71 accuracy не доказывают смысловое различение. Выбор threshold по balanced accuracy, дополнительно local pair calibration logistic на observed training labels (без target identity/источника как входа), отдельные train/validation группы лексем, тест не участвует в подборе.

| режим | HELD balanced | HELD без точного примерa balanced |
|---|---:|---:|
| native64 |.521|.509|
| token |.556|.584|
| corpus context |.540|.556|
| gloss corpus |.519|.541|
| gloss parent |.526|.533|
| обучаемая комбинация all |.574|.567|
| обучаемая комбинация no-exact |.566|.581|

Улучшение обучаемой комбинации над простым token очень малое и не переносится надёжно на независимый source subset. Не объявляем семантический классификатор готовым. Нужна дополнительная наблюдаемая смысловая геометрия, различение полисемии, operator/context-aware qualification. Не подгонять тест, не использовать inferred sense как факт.
