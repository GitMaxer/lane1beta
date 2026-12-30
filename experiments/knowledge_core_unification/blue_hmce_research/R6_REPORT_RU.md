# R6 — распределение физического углового бюджета между role/path

9/9 независимых синтетических CPU миров (5623/5639/5641 × stable/context-local/random-view), 41 184 уникальных источника, 741 312 квитанций 18 заранее заданных вариантов. 159.49 с CPU, peak RSS192204 KiB. 4/4 unit tests. Только отделённое измерение geometry64, не нативное обучение/CA3/Cortex/Mesh/SLL/EOS. Стабильная идентичность и роли/порядок получены из точного source witness. Все мосты FIT/CAL, readout FIT-only, held dyad/path groups disjoint.

## Причинная находка: универсальной угловой дозы нет

При одном и том же фактическом глобальном угле .35 рад к исходному physical64, можно менять энергию *направления* tangential perturbation между ролью и порядком (не ватт/джоули), оставляя другие блоки без внутреннего поворота. Кандидат сравнивается с одинаковой глобальной дозой и случайным касательным в том же канале. Точный per-channel tangent orthogonal to q_i, нормированный. Mixed = sqrt(1−f)*role tangent + sqrt(f)*path tangent, глобальный выход norm1. Stock0 rad. Все варианты фиксированы до runs; нет held optimization.

Held joint, 672 противоположных пары каждого закона (новые dyad + path composition), число полностью правильных Role / Path / Paraphrase joint:

| Context-local sensor | Role | Path | Para |
|---|---:|---:|---:|
| Stock | 623 | 68 | 130 |
| Full local measured | 638 | 79 | 169 |
| Full shared measured | 669 | 292 | 398 |
| Shared mix 25% path | 666 | 255 | 358 |
| Shared mix 50% path | 666 | 368 | 448 |
| Shared mix 75% path | 663 | **429** | **504** |
| Shared path-only | 623 | **460** | 498 |
| Shared role-only | 662 | 66 | 134 |
| Same-channel mix random | 567 | 30 | 56 |
| Same-channel path random | 622 | 16 | 39 |
| Global random | 496 | 49 | 95 |

**Отдавать всю дозу path не всегда полезно**: path-only даёт выше чистую траекторию, но хуже сохраняет роли/совместное выражение, чем .75 mixed. Скрытая additive relation: context-local stock796/1344, full shared835, mix75 833, mix25 859, role-only shared887; полезный баланс отличается в зависимости от задачи. Modular relation около 25% у всех. Это не нативное приобретение relation.

На stable-local sensor обратный эффект: full shared 672/666/666; stock672/626/629; shared mix75 672/500/522, path-only672/448/472, same path sham672/211/320. Канонический path-only605/672, тоже не лучше full shared. Таким образом гипотеза «увеличить дозу path» подтверждается **при конкретной неоднородной измерительной геометрии**, отвергается как универсальное решение.

На random-view map qualification rejects all, stock path1/672; canonical path31, shared path1, all joint≈0. Даже при role-only можно увеличить роль (501/672 против stock22) как следствие supplied evidence, но не полноценное совместное выражение.

### Механизм

Историческая full shared transport исключает typed identity из z, но затем проецирует z в глобальное касательное пространство q. На стабильном сенсоре средние доли squared tangent energy: identity .676, role .113, path .112, context .099. На context-local: identity .179, role .342, path .358, context .120. Это изменение амплитуд блоков (не обязательно поворот identity), а не буквальное помещение информации в identity. При почти совпадающем role/path local chart, стойкое направление касательного мало, его нормирование до всей дозы усиливает измерительный остаток. В отдельном stable seed минимальные проектированные role/path norms .023/.025. У R6 whole-plane и within-channel plane фактически разные механизмы. Нельзя приписывать выигрыш большему углу: угол общий.

По всем 2016 held opposite pairs: full shared1680/958/1066, mix75 1526/929/1026, mix50 1699/911/1018, role-only1832/696/763, stock1317/695/759. Смешанные агрегаты скрывают контекстную развилку; не выбираем одну универсальную схему.

## Доза и воспроизводимость

No abstentions на всех исходных источниках, max norm error5.97e−8; max angular error2.99e−8 (включает stock numeric roundoff), exact role/path energies по каждому выбранному f в пределах FP64. Все raw output, source/base, tangent SHA и фактические направленные энергии, FP64 measured maps, readout W, predictions и held pair counts сохранены. Независимый verifier вновь обучает **только FIT/CAL** measurement map, пересчитывает source-conditioned tangent и output для каждой квитанции, сверяет exact bytes/angle receipts, затем replay predictions. Это доказательство вычислительной воспроизводимости в одной CPU среде, не переносимость на T4 или native.

R7 заранее фиксирует две гипотезы: измеренная path-context heterogeneity как независимое CAL-свидетельство для квалифицированной адаптивной дозы; точное factorization full tangent на radial block amplitude redistribution и internal angular variation. Новые seeds и раздельная role/path heterogeneity, abstain без global path qualification.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m unittest -v test_tangent_allocation
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 tangent_benchmark.py --out r6_reproduction
python3 summarize_r6.py $(find r6_reproduction -name report.json | sort) --out r6_reproduction_aggregate.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 verify_r6.py $(find r6_reproduction -name report.json | sort | xargs -n1 dirname)
sha256sum -c R6_RAW_MANIFEST.sha256
```
R6_PREREGISTRATION.md, R6_AGGREGATE.json; raw archives r6_primary_part1/2/3.
