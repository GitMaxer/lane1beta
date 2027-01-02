# GOA: обучаемое межпространственное ранжирование и адаптивный бюджет

Независимый opt-in компонент по A10/A11 и B01–B03. Не меняет HKB, Cortex, Mesh, native weights или точную логическую семантику. Кандидат, а не доказательство или разрешение на действие.

## Реализация

`LearnedOperator` получает объявленные `Scope(source, chart, generation, objective)`, независимые FIT/CAL данные `(X,Y,target)` и уникальные строковые идентификаторы. Объектив фиксирован до fit. Модель `s(x,y) = [x;y]·w + Σᵢ (x·uᵢ)(y·vᵢ)` с rank2 по умолчанию. Инициализация moment range, ALS на 2d+dr столбцах, не n×d²; два ridge solve на цикл, шесть циклов по умолчанию. Сравнение с аддитивной линейной регрессией, фиксированными ортогональными rank-r направлениями (тот же размер коэффициентов), TensorSketch с явной таблицей хэшей/знаков (меньший размер состояния). В FIT только обучение, в CAL подбор класса при парном превосходстве >10% и >2 эмпирических стандартных ошибок; обученный nonlinear класс должен обогнать все три контроля. Это практический консервативный критерий, не доказанная доверительная граница: повторный выбор класса и зависимость наблюдений могут нарушать его интерпретацию.

Выход `score(scope,x,y,held_ids=..., budget=...)` только `candidate_only` или `refused`, никогда не меняет точную семантику. Смена объявленного источника/поколения/чарта/цели, пересечение IDs, явный выход за FIT/CAL envelope, не-конечные данные и не-ranking objective отказывают. FIT и CAL SHA256 сохраняются. Массивы bytes-backed и fitted object защищён от обычного присваивания. Идентификаторы обязаны поступать из внешнего валидированного владельцем источника; независимость рядов, аутентичность источника и скрытую смену закона сам класс не способен доказать. Это не криптографическая авторизация.

`AdaptiveUtility` сохраняет точную операцию и её базовую стоимость. На наблюдаемых парных исходах (разность полезности дополнительной работы минус базовой) учит только выделение extra credits, без ухода из установленного бюджета. Учитывает цену, CAL остаток q90 и парный CAL gain; обязательные/защищённые ответы никогда не получают extra. Не выбирает семантический класс, не вызывает оператор и не выдаёт разрешение. Реальные измерения стоимости и source-verified парные `gain` ещё должен предоставить владелец.

Ограничения: D≤512, 4096 строк на split/query, максимум 8M элементов design/Gram; numeric budget обязателен, целое 0..100M. Work proxy: 12d на пару + 4dr для factorized либо явная консервативная FFT proxy; это не счётчик фактических FLOP/CPU/ATP. Недостаток reservation → `deferred` до вычисления проекции. `LearnedScoreCall`/`UtilityCall` и `dispatch_learned` — явные типизированные запросы для единого GOA dispatch; ни один штатный оператор не подменяется автоматически. Utility budget выражен в declared credits, не в физических тиках.

## Новая независимая synthetic confirmation

18 панелей seeds 20411,20431,20441; D16/32, FIT=1024, CAL=256, HELD=64 queries×8 candidates. Полезность зафиксирована до поиска, никакого обучения на held. A11-style synthetic laws, обычный Gaussian input. 8/8 локальных unittest.

| Закон | Adaptive /384 | Linear | Fixed orthogonal | Sketch | Rank2 (без gate) |
|---|---:|---:|---:|---:|---:|
| Rank2 |376|84|76|95|376|
| Additive |370|370|369|368|353|
| Dense |62|62|66|87|102|

CAL выбрал rank2 на всех 6 rank2 панелях, linear на всех additive и dense. На dense fallback уступает не допущенному заранее rank2: защита не является универсальной оптимальностью. При скрытой смене ориентации при неизменных observable scope и входе rank2 падает до 65/384. Эта смена не выявляема без нового source witness; запрещена претензия на robust shift. При известной смене scope выдаётся refusal, при observable shift — refusal. Rank2 и fixed имеют 48d bytes коэффициентов; Sketch 42d, линейный 16d. Это одинаковый верхний предел полезного состояния одного оператора, не полный процессный RSS: весь resident набор моделей и guards/IDs больше, отдельно приведён в JSON; временные solve-workspaces и Python metadata не измерены. Никакого заявления о runtime latency или общем memory выигрыше.

Utility: 3 новых seed 20501/20507/20519, 768 held случаев, 232 extra, защищённые 0 дополнительных. При одинаковом числе extra: суммарная net utility +208.97 против −41.31 у заранее seeded random eligible allocation; full eligible −148.89; base-only 0. Скрытый инвертированный закон даёт −301.77. Это синтетическая разделимость наблюдаемой полезности; не доказательство корректности на HKB, не семантический score. Для actual qualification требуются exact runtime source, независимые physical owner/episode groups, matched cost/latency (включая rejected work), fresh chart change/stale controls, adversarial hidden shift и реальные исходы до/после. A12 device near-tie требует exact/certified fallback; A13–15 transport/spectral/curvature certificates нельзя заменять этим обученным score.

Воспроизведение: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_operator_library.test_learned_operator -v`. `confirm()` и `utility_confirm()` в тестовом модуле сформировали `learned_results.json`.
