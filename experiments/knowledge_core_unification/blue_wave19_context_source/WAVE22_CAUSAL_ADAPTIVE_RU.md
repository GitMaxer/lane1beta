# Wave22C — причинная локальная ревизия M и адаптивная вычислительная геометрия

## 1. Новые нативные источники и строго локальная коррекция

Три квалифицированных новых владельца: 11329 (context1), 11333 (context2), 11353 (изменены только три tuple в context1; новые literal names/codebook). 11359 — независимый отрицательный baseline, 34/54, EOS34, заранее заданный gate 36/54 не пройден; новых M1 claims нет. Источник actual HKB, co-witness packets, independent source-held observations. M0/M1/M2 разные canonical generations, неизменная Θ, одна и та же нативная W/chemistry/runtime pin внутри каждого кандидата. Прежняя физическая строка — выученный навык, а не текущий факт. Текущий M выбирает ранее освоенную строку только при source conflict и проверенной истории.

| seed | frozen M0 против M1 (затронутые) | M1 без ремонта | qualified | nearest (тот же M1/gate) | derange | непричастные exact receipts | M2 exact receipts |
|---|---:|---:|---:|---:|---:|---:|---:|
|11329|0/18|6/18|18/18|18/18|6/18|36/36|54/54|
|11333|0/18|2/18|13/18|13/18|2/18|36/36|54/54|
|11353|0/6|2/6|6/6|6/6|2/6|48/48|54/54|

**37/42 против 10/42** затронутых поверхностей, baseline frozen M0 **0/42**; 120/120 защищённых actual physical receipts и 162/162 возврат. 18+18+6 поверхностей = 21 независимый tuple с двумя формулировками. Qualified оба варианта 9/9,6/9,3/3 соответственно. 81/81 наборов кандидатов TV и простого class-index совпали, так что повтор дорогого физического прогона для class-index не нужен. Вместе с Wave21: 66/78 правильных изменившихся ответов при M1 qualified, 16/78 обычного M1, 0/78 frozen M0; но не заявляем самостоятельную новую физическую строку или превосходство над сильным типизированным чтением. На seed11353 новый codebook и локальная корректировка одного контекста не меняют 48/54 непричастных поверхностей ни в одном repaired arm. **16 660 истинных CPU тактов** в новых четырёх прогонах (3×4860 +2080).

## 2. Guard пластичности и источник

Guard2 на новых 11367 и 11371: 3 636 + 3 680 actual ticks, W doses 52.215749/52.213851 и 49.456942/48.163765. В обоих решениях stock выбран до HELD. 11367: CAL2→2, old +4 но одна старая ошибка и 6 EOS losses, HELD6→6. 11371: CAL4→3, old −5 и 4 EOS losses, HELD9→13; guard сознательно отказал приросту held, который стоил доказанного прежнего навыка и EOS. Не оптимизировать только held accuracy. Четыре fresh prospective owners: .75 residual не принят ни на одном. Это **отдельная отрицательная** находка; новый class-aware residual рассматривается как иной кандидат.

Cached private verified source read: 3 seeds ×3 реальные generations, точные FIT/CAL/GUARD samples и source pins, троекратный corrupted derived row отказ с восстановлением. Мед. warm replay/cache 3.78×, cold не всегда быстрее. Комбинация immutable ledger и validated current cache: 9/9 точное совпадение полного chart refit и ledger model, protected state и возврат старого знания. Мед. full fit / combined 4.28× и plain ledger / combined 3.89× на этом стенде; не скорость общего организма, не обещание при cold cache. Неверифицированный callback reader отказан. **Без W writes.**

## 3. HMT-3 independent physical seam test

Два frozen disposable stock owners 11367/11371, actual full registered vocab 50 257, 4 source-CAL forms each, full configured dwell. Source cue захвачен из реального native post-temporal input; controlled plane direction вычислен из actual source BPE sparse addresses, **не** закон HMT-2, не end-to-end intervention и не новый training. Initial harness ошибочно захватывал tokenizer outside evaluation transaction; полная экспортированная state hash проверка отказала. Исправление: capture source IDs/coordinates/target inside rollback scope, затем 8/8 четыре-arm probes preserve полный owner hash и canonical anchor. 208 actual ticks (включая 8 native free reads и 32 four-arm физические окна). Исходные неудачные попытки отдельно: 20 проверенных free ticks, дополнительные probe windows не подсчитаны без сохранённого receipt. Два qualified controlled responses (одна и та же source form на двух owners; odd .00666 и .00875), 4 observed_silence, 1 no_positive_credit, 1 event_boundary. Нет достаточного fit/held/protected набора для допуска HMT causal route, никаких weight writes. В частности изменение score при observed_silence не является локальным credit. Источник HMT3 `04f1bbf`; точные тесты и исправленный harness сохранены.

## 4. Резонаторное многомерное вычисление — математическая отдельная линия

Мотивация: [Frady et al., resonator networks](https://arxiv.org/abs/2007.03748) и [Kent et al., факторизация VSA](https://arxiv.org/abs/1906.11684). Независимые случайные role codebooks, noisy Hadamard product, измеренный noisy cue для одной роли (не oracle role ID), отдельный CAL порог. Сравнение при **одинаковых leading dot-product budgets**, а не одинаковых всех FLOPs; actual seconds сохранены. Это не source-native semantic learning и не превосходство над явным типизированным знанием (другая информационная ситуация).

24 панели ×96 held, четыре seed. На K=3 exact enumeration/paired coordinate сравнимы или лучше. На K=4:
- C16, D512: resonator 280/384, paired 122/384, single coordinate22/384.
- C32, D512: 85/384, paired27/384, coordinate3/384.
- C32, D1024: 176/384, paired28/384, coordinate8/384.
Мягкая калиброванная likelihood не универсальна (особенно слабый aux cue C32 D512); сильная отрицательная абляция сохранена. Exact shortlist hybrid на свежих seed K4 C16 D512 287/384 vs285, paired117; C32 D512 81/384 vs74, paired35, но C32 D1024 186/384 vs198. Guard уверенности отдельно; не заявляем гарантированную глобальную сходимость.

Append-only 25% новых role values: 1024/1024 старых bound products exact, old dictionary rows exact, но при росте cardinality появляются ошибки retrieval, даже при полном бюджете. Монотонная геометрия не гарантирует монотонную компетенцию. Применён **adaptive resolution**: immutable 512D prefix; для неоднозначных случаев второй 512D block. Сравнение с фиксированным 1024D и случайным escalation при том же количестве. C16 (4×192) 689/768 против 663/768 full и 542/768 random, 0.639× scalar-products. C32 сложнее: 404/768 vs377, но 1.122× cost, поэтому нужно условие допуска.

Проспективный budget gate (новые четыре seed, CAL noninferiority lower >=−0.05, expected cost <=90% full, confidence calibration): C16 4/4 выбирает adaptive, **697/768 vs674/768** full, **0.595× scalar-products** (−40.5% на этом detached search); C32 4/4 выбирает full, 360/768, cost1.0, не переплачивая за бесполезную ступень. Не учитываем однократное исследовательское обучение/калибровку в deployment budget; учитываем все исходные experimental comparisons отдельно.

## 5. Воспроизведение

Python modules `wave22_native_revision`, `wave22_local_revision`, `analyze_wave22_native`, `wave22_guard_retention`, `audit_wave22_cached_read`, `audit_wave22_combined_ledger`, `wave22_resonator`, `wave22_resonator_controls`, `wave22_resonator_hybrid`, `wave22_resonator_growth`, `wave22_resonator_resolution`, `wave22_resonator_budget_gate` in this package. Use `--help` for predeclared seeds and output paths; source raw receipts stored compressed XZ; all actual physical clock counts in each native JSON, source and owner pins included. HMT full-vocab diagnostic uses local own disposable snapshot generated by `wave22_guard_retention`, not a master checkpoint; snapshots not published. Production untouched. CPU torch2.9.1+cpu, CUDA unavailable (0 devices).

## 6. Обучаемые межконтекстные мосты — предварительная диагностика идентифицируемости

`wave22_bridge.py`: шесть seed × deterministic/mixed/random actual HKB, выведенная из anchor-FIT topology, локальный FIT скрывает три tuple. Independent CAL только на совместно наблюдённых клетках; HELD именно отсутствующие local FIT keys. Deterministic: typed permutation 298/298, soft bridge144/298 и typed transition144/298. При фиксированной диагонали пропущенных ключей у части seed исчез весь один anchor-class (из-за x−y вместо x+y); строка stochastic operator не идентифицируема. При этом permutation использует сильное предположение биективности и восстанавливает недостающую строку по исключению. Это не сравнение обученных операторов при полном классовом покрытии. Mixed: NLL soft .8810 vs typed transition .8846, 5/6 CAL admits; random 0/6 soft admits. Подготовлена проверка source-only class-balanced omission — без просмотра held labels; отрицательный unbalanced результат сохранён.

`wave22_probabilistic_lease`: девять дополнительных частичных ревизий при явно фиксированной Θ, в том числе прежние topology-reselection refusals. Current probability set calibrates on source-disjoint CAL, independent GUARD enforces coverage, missing support returns refusal. 11407/11459 защищено 18/18 непричастных carriers, 11417 — 9/18, отдельная сверка показала: второй непричастный контекст уже был unqualified в M0, а не потерян при новой ревизии. Это ограничение исходной квалификации, не повод молча обходить guard. Следующий кандидат переиспользует сертификат только при точном совпадении всех FIT/CAL/GUARD observed records и posterior для целого неизменного контекста; изменённая область сохраняет свежий отказ. Никаких нативных claims из геометрического результата.
