# M163 — независимый Word-in-Context аудит, noncommercial

WiC CC-BY-NC4.0, только внутреннее исследование SDO Lab; сырые предложения и веса не публикуются. 2048 CAL примеров, целевые слова CAL и 1400 HELD disjoint. Target token исключён из пары; native64/corpus context и observed WordNet gloss posterior rank без target sense label. Точная WordNet example overlap отдельно отфильтрована: 203/1400 HELD остались. WordNet является источником наблюдаемого лексикографического знания, WiC — независимая человеческая оценка контекстных пар, с частичным совпадением источника примеров.

Первый тест по accuracy-optimized threshold не дал общего преимущества: на полном HELD native .503, corpus .505 (1326 покрыто), gloss corpus .481 (949), parent .476. На подмножестве без точного примера native .714, corpus .712, gloss .681; это сильный сдвиг распределения и возможный дисбаланс классов, не доказательство semantic discrimination. Strict selective coverage мала и ошибки сохраняются. Следующий тест — balanced accuracy и независимая source/lemma-disjoint калибровка, а не переоптимизация по HELD.

Источник [WiC](https://pilehvar.github.io/wic/), [Pilehvar & Camacho-Collados](https://aclanthology.org/N19-1128/). Исправлено чтение OEWN example dictionary text, повторный запуск успешен.
