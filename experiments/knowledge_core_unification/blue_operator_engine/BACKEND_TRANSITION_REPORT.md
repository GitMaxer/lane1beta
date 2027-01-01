# Tensor backend transition: online measured-cost policy vs strongest static

**Итог: NO-GO для online переключателя backend в текущем размере ядра.** Даже при реально различающихся support, capacity, fanout и locality HKB проще фиксировать быстрейший backend таблицей `kind × width`, откалиброванной отдельно. Адаптивный выбор *семантического оператора* — другая задача; этот отрицательный результат относится только к математически эквивалентным способам вычисления уже выбранного TensorSketch.

## Инженерный кандидат

`backend_transition.py` — экспериментальная opt-in библиотека. `BatchGeometry` регистрирует однородный пакет страниц с неизменными signed hash tables; никакой кеш таблиц попарных адресов и никакого кеширования значений знания. Контроллер выбирает **один backend на пакет**, выполняет каждую страницу ровно один раз, использует только действительно измеренное время исполненного пакета. Контекст: modality, width, input role dims, bin реального active pair support, bin fanout, повтор предыдущего geometry instance. Bounded EWMA (`α=.2`, LRU максимум 128 контекстов) стартует из FIT-only cost table, exploration не более одного пакета из 16 (бинарная тишина не исследуется). Sham использует тот же executed feedback, но причинно перемешанный между текущим и другими известными *прошлыми* контекстами (bounded 8-entry history), не подмену отложенным будущим измерением. Ни цель, ни будущая стоимость, ни дополнительный пробный backend не доступны decision policy.

**Строгий bitwise режим:** без `allow_mathematical=True` требуется явно pinned `strict_backend` и fixed mode; adaptive substitution запрещена. Даже при математически равных TensorSketch, IEEE accumulation order различается. Вычисление с float tolerance является отдельным режимом; не подменяет ранее квалифицированные нативные bitwise parity benchmarks. Бинарные действительные zone events проходят существующий exact ZeroGateBinarySketch, включая нулевое короткое замыкание; FFT для бинарного режима не допускается. Не утверждаем пропуск самого физического тика.

Все политики имеют одинаковые зарегистрированные операторы, zero buffers, максимальный fanout8 и консервативный product cap 8×512², FFT bin ledger cap 8×257, modeled array scratch cap512KiB. Последний — ограничение модели известных временных массивов, а не строгая гарантия Python RSS/аллокаций. Нет дополнительной работы для exploration кроме выбора одного альтернативного допустимого backend. `prior` и `analytic` не строят FIT таблицы; `fit_width` сохраняет только 12 статических winners; support-static хранит precomputed winners. Это устраняет искусственно одинаково дорогой setup при сравнении.

## Новая смешанная нагрузка

Не повтор fixed-width из прежней TensorSketch серии. 3 фактических типа исходных чисел:

- реальные typed HKB external witness Fields (синтетические источники, но actual KnowledgeBody public factual forward/reverse capture), 12 событий на owner; две ролевые срезки 24×24 и 24×16;
- ранее действительно записанные native C h (dense 64D, точный архивный frame SHA и ролевые срезки), owner 12149/12157 и phasor owner 13411/13417;
- реальные бинарные 2×128 zone-spike arrays, lossless base64 raw bytes + SHA, из phasor AB (изолированные windows) и native bridge rep0/dense_copy (continuous, иное распределение активных тиков), не синтез из counts.

FIT owners `(13971,12149,13411)` и `(13973,13411,13721)`; HELD строго source-owner disjoint `(13979,12157,13417)` и `(13983,13417,13723)`. Из одного actual h могут извлекаться несколько ролевых пар; нет заявления о независимости всех accesses. Controlled schedule 384 batches/stream: 96 hot blocks, 144 rotating pages, 144 support/capacity shifts, widths 32/64/256/512 (по 96 каждого на stream), fanout 1/2/4 по108 и 8 по60, типы по128. Чередование реально различных signed hash tables и repeated instance, locality schedule **не** измеренный CPU hardware cache miss. Каждый held stream: типизированный support 4–16/20 по левой роли, 15/256 typed zero pairs, native C плотный 24/24, physical binary 179/256 silent pairs и насыщенные actual bursts. Фактические значения исходных векторов не модифицировались. Width/fanout/locality — управляемые инженерные условия, не реальные ZAP decisions.

768 FIT batches; full sequential locality playback отдельно для каждого кандидата, 3 timing repeat в случайном порядке, не сразу все кандидаты на одной горячей задаче. FIT-width выбирает среди dense/event/direct/FFT (для binary dense/event/direct, zero-gated), FIT-support уточняет modality+width+role dims+support+fanout+hot, с FIT-only backoff. Strong established fixed prior: typed-direct, C dense32/64 direct256/512, binary zero-gated dense; ранее cached-pair дополнительная память сознательно не используется ни одной рукой. Analytic — прозрачная conservative arithmetic/support heuristic, а не hardware speed oracle; FFT complexity model отдельно от executed integer counters.

768 distinct held batches, 4 повторения каждого из 6 контролей, порядок целого stream меняется; новый causal controller на каждом repeat. Timing внешнего вызова включает support scan, выбор, фактическое исполнение, elapsed observation, update. Проверки полного результата и diagnostic exact ledger выполнялись после целого timed stream, не грели следующую page между измерениями. Статические и adaptive arms получают тот же FIT, одинаковые исходные streams и registration. Posthoc 1/16 fixed sample held backend minima рассчитаны отдельно после online, никакой обратной связи в алгоритм. Это оптимистичный reader-only ceiling, а не истинный online oracle.

## Результаты

После первичной проверки устранены лишний FIT-copy setup у fixed prior, неравная дорогая sham-контекстная выборка и warm-task FIT timing; итог ниже — исправленная полная sequential-locality calibration и те же source panels. Предварительный replay архивирован, **не** суммируется с финальным и не новая независимая выборка.

| Политика | Held stream1 µs/batch incl setup | Held stream2 | Среднее |
|---|---:|---:|---:|
| Established prior | 37,33 | 39,24 | 38,28 |
| **FIT kind×width static** | **37,19** | **38,37** | **37,78** |
| FIT support×width static | 39,35 | 40,93 | 40,14 |
| Analytic operation/support quote | 46,81 | 49,17 | 47,99 |
| Adaptive causal EWMA | 41,88 | 44,21 | 43,05 |
| Shuffled-history measured sham | 42,68 | 44,48 | 43,58 |

Adaptive медленнее сильнейшей статической на 12,6% и 15,2% по двум owner streams. Сама зафиксированная reader-only работа также медленнее: 37,49/39,63 против 36,06/37,25 µs, т.е. дополнительная цена не только из-за поддержки/decision; exploration и шум measured latency ухудшают реально выбранный backend. Обоснованной победы над sham нет. Full mean steady-state overhead (без setup) adaptation 2,82/2,96µs, FIT-width 0,96/0,94. Даже optimistic sampled held best-backend gap у FIT-width ~1,09/0,88µs меньше этой дополнительной цены. Не обнаружена прибыльная подгруппа ни в одной из трёх locality phases, ни по modality, ни по fanout1/2/4/8 (paired timing medians, все направления в raw). FIT-width выбрал **dense32/64, direct256/512** для C и данного mixed typed schedule; binary zero-gated dense для всех width. Это не опровергает предыдущую typed-direct при иной fixed 64D HKB page workload: этот mixed experiment содержит многократно разные hash geometries/fanouts. Prior direct typed оставался конкурентным и сравнивался напрямую.

### Численная и материальная граница

- 9 888 actual executed bindings/policy (две held с 4 timing repeats), итого 59 328, 100% mathematical parity относительно explicit outer reference; это 768 distinct controlled batches, не 59 328 независимых источников. Predeclared tolerance ≤1e−12×max(1,‖x‖₁‖y‖₁); max scaled drift across all policies 6,99e−17. Binary integer responses: **20 160/20 160 bitwise exact** across policies; общего bitwise parity float нет (например adaptive 7290/9888, FIT-width 7304/9888). Поэтому backend choice не внедряется скрыто в native parity mode.
- Analytic известный `products_known` 10,062,488 плюс 9384 FFT bins, FIT-width 114,611,200 и без FFT; analytic намного медленнее. Счётчик products не включает unknown FFT arithmetic и не равен инструкциям/энергии. Adaptive 127,261,995 known products +18,246 FFT bins; нет даже доказанного снижения работы. Реальные точные integers/float responses и диагностические counts в receipt. Контрольные backend evaluations после timing не выдаются за online work.
- Каждый stream: одинаковые ~1 009 152B signed hash arrays и 338 944B static binary zero buffers всего зарегистрированного pool (148 groups, 166 batches). Не память одного физического тика. FIT-width static metadata lower-bound1924B, online state128B; adaptive FIT profile109208B, online table54336/63336B, history1520B (приближённая нижняя граница Python metadata, не RSS). 102/125 контекстов из128; exploration 16/22 на384 calls; не используем результат будущих проб.

## Рекомендация

Не включать measured-cost online adaptive backend switching для CPU в нынешнем диапазоне ядра. Статическая offline таблица width×known modality, если смена hardware/политики действительно оправдывает отдельную calibration, дает почти весь измеренный выигрыш без поддержки/online EWMA. Уже квалифицированные exact PreparedSession, physical zero gate и semantic operator selector остаются самостоятельными результатами. Если backend transition нужен для совершенно иной аппаратуры/размеров, сначала измерить настоящий headroom с одинаковым storage budget и явной floating/bitwise политикой. Здесь **0 новых native ticks**, GPU не применялся, core/main не редактировались.

Файлы: `backend_transition.py`, `test_backend_transition.py` (6 tests), `benchmark_backend_transition.py`, `backend_transition_evidence.json.xz`, summary и SHA index. Полные исходные пары, опорные архивные SHA, FIT-only профили, signed geometry seeds, held schedule, выбранные backend/update/latencies/error/ledger, raw posthoc oracle sample сохранены. `..._pre_tightening` — сохранённый предварительный replay тех же streams, не отдельное подтверждение.
