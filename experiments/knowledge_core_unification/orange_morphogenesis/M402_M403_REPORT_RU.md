# M402–M403 — ограничение слабой композиции и открытие *неизмеренного* ребра

## M402 — отделение достоверного плана от переносимости эффекта

M401 показал правильный структурный план, но эффект часто неверен. Здесь FIT per-channel модель всего 2 коэффициента (ridge family или sum, prior как нулевой оператор), дисперсия из leave-one-FIT-group-out ошибки. CAL-A выбирает candidate per channel, независимая CAL-B из 4 групп принимает канал, только если >=3/4 paired gains положительны и средний NLL gain >=.005. Это инженерный guard, не статистический population bound. При всех нулевых коэффициентах никаких query; при ненулевом запрос строго два соответствующих opaque действия. Source-linked graph withdrawal отзывает receipt. Commit не активирует runtime.

48 panel (24 прежних M401 и 24 новых), 37/48 qualified графов, 37/37 корректных structural plans. HELD 1554 sign targets; 140 CAL-A каналов предложили контекст, только 34 прошли CAL-B, 25/37 планов запрашивали данные.

| Режим | NLL | correct/1554 | query packets |
|---|---:|---:|---:|
| Prior | .52825 |1259|0|
| Ungated CAL-A | .58027 |1249|518|
| Guarded CAL-B | .53987 |1255|350|
| Direct sum |1.04383|922|518|

На новых 24 panels 22 qualified, prior .53047 vs guard .54111 vs ungated .60050. Guard уменьшает вред и запросы, **не превосходит отсутствие контекста**, значит не default и дальнейшее forcing составного численного прогноза нецелесообразно.

## M403 — одно целое действие отсутствует в FIT и CAL

Следующий более строгий тест: шестой opaque action ID известен только как имя отсутствующей переменной. **Ни одного измерения этого действия** не подаётся в FIT/CAL; допускаются только пять observed action profiles на независимую группу. Ни endpoint labels, ни значение/направление missing edge не раскрыты. 75 M400 rank2 triangle/rank3 inverse candidate spaces проецируются в пять наблюдаемых координат, ортогональная проекция restricted range, covariance FIT-only и max-permutation CAL across 75, strict unique agreement. Неразличимые completion hypotheses должны дать отказ. Rank3 не идентифицирует двухшаговый цикл. После квалификации можно выдать inferred inverse partner и two-hop composition, без исполнения.

24 новых repeated participant-disjoint panels HAPT, 13 FIT/9 CAL/7 HELD. Все endpoint labels только oracle после FIT:
- 23/24 FIT правильно завершили topology неизвестного ребра; 14/24 qualified, все **14/14 exact signed topology**, 0/24 independently shuffled допущены. Никакого forced prediction для 10/24 refused.
- На 14 qualified panels 588 ранее не измеренных целевых sign channels HELD: true learned inverse transfer `-delta(partner)` 426/588, squared error 64.706; два learnt compositional edges 353/588, SSE75.832; neutral zero 199/588, SSE162.987. Reverse vs composed использует один против двух query packets; inverse превосходит прямую композицию, не доказательство универсальности.
- 14/14 withdrawal blocks graph receipt. 2/2 M403 synthetic/validation tests: rank2 и rank3 partial exact, отсутствующий target input запрещён, projector idempotence; 1/1 M402 source lifecycle test. No native speech; next isolated native missing-target comparison against strong equal-norm same-observer wrong-edge and population inverse controls.

Источник [UCI HAPT](https://doi.org/10.24432/C54G7M), неизменный SHA. Повторяющиеся участники между panel, не 24 независимых корпуса; restricted six-action graph hypothesis not arbitrary structure.
