# M306 — адаптивная размерность для многопереходных знаний высокой степени

Расширенная независимая проверка actual OEWN 107 519 competing IDs, 86 184 observed subjects. 72 source queries на 3 новых atlas seed, по 24 в каждой группе максимальной степени узлов на пути: 1–3, 4–10, 11+. Oracle strata выбраны до HDC decode; ни один oracle target не подставляется. Сравнение fixed256, fixed1024 и текущих adaptive256→512→1024 с/без split fallback. Каждое найденное ребро source-qualified, неизвестное или непрочитанное остаётся unresolved.

| Mode | Exact query /72 | Actual paths /111 | High degree exact /24 | Mean query batch s |
|---|---:|---:|---:|---:|
| Fixed256 |55|68|7|1.122|
| Fixed1024 |72|111|24|3.497|
| Adaptive |72|111|24|1.461|
| Adaptive + split |72|111|24|1.294|

**Adaptive** сохраняет 72/72 exact и 111/111 paths при 2.39× ускорении detached CPU vs fixed1024 на сопоставимом batch, 0 ложных complete. 54 query хватило max256D, 12 требовали512D, 6 —1024D. Суммарная ширина 179 успешно квалифицированных witness 53 504 против 183 296 (−70.8%, не оценка total memory/read FLOPs: adaptive неуспешные попытки учитываются во времени). Split не понадобился; его небольшое временное преимущество не связано с изменением алгоритма. Это аргумент за adaptive dimensions и source proof, не за уменьшение всех полей. [Open English WordNet](https://en-word.net/downloads).
