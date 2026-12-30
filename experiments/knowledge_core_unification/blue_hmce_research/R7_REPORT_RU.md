# R7 — независимая CAL-квалификация адаптивного углового бюджета + radial/angle

15/15 новых CPU миров, 5651/5653/5657 × пять законов: stable, both-context-hetero, role-only hetero, path-only hetero, random. Гибридные источники независимые (derived world seeds). 70 216 уникальных источников, 842 592 квитанции вариантов, 306.63с CPU, пик155012KiB. 4/4 unit tests. Только синтетическая measured geometry64: настоящий native q **не имеет доказанных индексов** role[20:40] и path[48:64]; нельзя переносить индексы на организм. Никакого нативного read, обучение или EOS.

## Проверенная адаптивная гипотеза

Заранее фиксирована в R7_PREREGISTRATION: gate по FIT/CAL *измеренным* path chart: если global path map не квалифицирован — точный stock, доза0; если хотя бы один локальный context path map независимо квалифицирован — .35 рад, доля касательного path=.75, role=.25; иначе full shared .35 рад. Не смотрит known sensor law, labels, held outcomes. Контроли статические full/pathheavy с **тем же abstention**, sham с тем же schedule и фактическими факторными/channel энергиями. Все 15/15 gate выбрали предсказанный режим: stable/role-only heterogeneity → full (6); path/both hetero → pathheavy (6); random_view → stock (3). 14 076 исходных random-view источников abstain в квалифицированных режимах (точный stock); отчётный счётчик numerical tangent failure = 0, это не отменяет намеренного abstention.

Held joint, 6 448 исходных строк/3 224 противоположных пары: число полностью верных Role / Path / Paraphrase joint:

| Вариант | Role | Path | Para |
|---|---:|---:|---:|
| Stock | 2427 | 1328 | 1383 |
| Qualified static full | 2551 | 1744 | 1928 |
| Qualified static pathheavy | 2530 | 1694 | 1836 |
| **Adaptive source CAL** | **2543** | **2056** | **2146** |
| Exact schedule/channel sham | 2311 | 1206 | 1161 |

Итак, adaptive +312 path pairs и +218 joint paraphrases vs fixed qualified full, +362/+310 vs qualified pathheavy, за небольшую потерю8 role pairs относительно qualified full. Additive hidden relation 4164/6448 vs qualified full4187, stock4034; modular1659 vs1641, near chance. Random label1578/6448 ≈chance; нет самостоятельного semantic learning.

### Факторная проверка не просто «смешанная архитектура выигрывает»

| Закон | N pairs | Stock path | Full path | Pathheavy path | Gate path |
|---|---:|---:|---:|---:|---:|
| Stable | 644 | 559 | 594 | 402 | **594** |
| Role-only hetero | 716 | 678 | 699 | 529 | **699** |
| Path-only hetero | 576 | 40 | 187 | 366 | **366** |
| Both context hetero | 644 | 51 | 264 | 397 | **397** |
| Random view | 644 | 0 | 1 | 1 | abstain0 |

На path-only hetero joint paraphrase adaptive431/576, full299; на both context adaptive437/644, full351; на role-only full668/716, pathheavy527. Это отличает неоднородность **именно path** от общей context/role вариации. Gate не использует результат held. Предыдущий R6 результат воспроизводится в новых группах и раздельных законах. В random все измеренные карты отвергаются, abstain вместо искусственного пути; этим adaptive намеренно отказывается от части supplied-role gains. Предпочтение обусловлено целью совместного геометрического выражения, не максимальным одной метрикой.

## Радиальная vs угловая часть: почему full полезен на стабильном сенсоре

Exact tangent decomposition T=r+a: r_i = ((q_i·T_i)/||q_i||²)q_i, a_i=T_i−r_i. Обе части ортогональны q, взаимно ортогональны, оригинальный unit T восстановлен до FP64 tolerance. Radial changes block amplitudes only; angular rotates within each block. Средняя squared radial fraction full: stable .9071, role-only .3313, path-only .2996, both .3070, random .3005. **Большая доля радиальной коррекции сама по себе не доказывает причинный gain**. Stable: radial-only558/644 path ≈stock559 и radial sign sham557; angular-only482 vs angular matched sham339, combined full594 vs full factor matched sham517. Role-only hetero angular-only704/716 ≈full699, radial-only682≈stock678. Both context angular-only311 vs full264, pathheavy397; path-only angular-only262 vs full187, pathheavy366. Механический эффект совместной геометрии и dose allocation, не одна «энергия».

Matched radial sign sham сохраняет per-block squared-energy и меняет направление amplitude redistribution; angular same-channel sham сохраняет энергию каждого блока; combined factor sham использует те же доли. Exact max norm error5.97e−8, angular error2.99e−8, нативная энергия/такты не измерены.

## Предложение для нативной проверки (не реализованное доказательство)

Нельзя перенести номера синтетических координат в реальный 64D q. Сначала получить *реальные* пары q в одной owner snapshot: один фактор role orientation, один независимый порядок событий, удерживая identity, context, syntax, properties, query. FIT-only подпространства native q differences; калибровать на других парах и source groups, абсолютный signal floor, устойчивость ранга/направления и селективность против шаблона/других факторов. Если нет независимых temporal pair witnesses, native path gate **abstain**. Затем можно ортогонализовать path direction against role/identity and q, проверять total angle .35 и same subspace sham, full vs source-CAL path-heavy, без изменения teacher/W budgets. Не подгонять на held. Отдельно полный native CA3/Cortex/Mesh/SLL, free generation/EOS. R8 предназначен для аудита имеющихся 64D native q receipts; не новый owner и не 516D W read.

Все model/actual q bytes, source spans, geometry+tangent SHA, W and predictions, gate routes и подбор источников сохраняются. R7 не является доказательством native поведения. Уточнить реальные missing source cohorts перед любой инженерной интеграцией.

Воспроизведение (single CPU threads OMP/OPENBLAS/MKL=1): python3 -m unittest -v test_radial_transport; python3 radial_benchmark.py --out r7_reproduction; python3 summarize_r7.py [per-world report.json paths] --out r7_reproduction_aggregate.json; python3 verify_r7.py [per-world directories]; sha256sum -c R7_RAW_MANIFEST.sha256.
R7_AGGREGATE.json; R7_PREREGISTRATION.md. Raw archives r7_primary_part1/2/3.
