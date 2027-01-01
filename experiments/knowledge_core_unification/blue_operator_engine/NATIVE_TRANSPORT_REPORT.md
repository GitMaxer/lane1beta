# Adaptive physical transport — независимый fixed-W эксперимент

## Гипотеза

Произвольный изометрический подъём полного HKB resonance 24→64 уже
показал причинное влияние на физический input и full-vocabulary raw
scores, но ранний post-CA3 опыт уступил pre и angle-sham. Значит
изменение native input или высокая различимость сами по себе не
доказывают полезное чтение знания. Проверяем, существует ли
калиброванная геометрическая ориентация, которая лучше сохраняет
отношения исходного resonance в **реальном** Cortex/Mesh/SLL,
не используя target token IDs, lexical codebook или optimizer native W.

## Протокол заранее зафиксирован

1. Fresh Flat, 50 257 токенов, 2×128 cortex, штатное полное окно;
   inference с max_tokens=1, без legacy n-grams, adaptation release,
   online learning и дополнительных recovery. Используем действительную
   функцию native pure generation и observer actual first distribution;
   никаких accepted/teacher labels в этом этапе.
2. Шесть калибровочных подсказок с другими actual BPE role IDs (Victor,
   Nancy, Peter, Diana, Martin, Grace / inspect, count, measure, track,
   sort, clean / factory, studio, office, harbor, river, garage), не
   пересекающимися с роль/объект/context IDs целевой source-панели.
   Общая синтаксическая рамка допустима. В каждом измеряемом контуре
   W, вся начальная физиология и часы совпадают; после реального
   first-token rollout выполняется exact state rollback.
3. Записываем реальный raw post-CA3 native vector после pole/motor/prep.
   В общем CAL tangent complement строим 32 ортогональных направления.
   Для каждой из 6 CAL подсказок 32 независимые пары +/− в том же
   угле (sin=.22) и норме. Это 384 реальных первотокенных прогона,
   не статическая симуляция производной. Из actual 516D SLL features
   строится конечноконтрастный response operator; отсутствующие
   физические события учитываются и не подменяются. Никаких lexical
   score values/correct tokens в fitting. Actual raw full score hash
   сохраняется только как отдельная телеметрия.
4. Из всех A FIT/CAL наблюдаемых source-memory frames строится
   ковариация полного численного HKB resonance (source HKB обучен
   на независимых synthetic state observations, не lexical teacher).
   Фиксированный source operator выбран на A-CAL. Измеряемая
   физическая response spectrum и source covariance совмещаются
   изометрически: высокодисперсионные source оси направляем в более
   чувствительные физические оси. Это математический критерий
   `trace(S_R L S_J Lᵀ)`, не гарантия смыслового переноса.
5. Четыре lifts и stock: random orthonormal в CAL tangent complement,
   aligned sensitivity, same 24D sensitive subspace + независимая
   ортогональная ротация (sham), reverse sensitivity order.
   Все имеют одинаковые 24 единичных singular values, исходный
   resonance Gram сохраняется; sensitive и sham занимают один и
   тот же физический подпространство. На общем CAL tangent complement
   совпадает и полный presented-input Gram для произвольной
   общей source-code панели. На HELD raw vectors полного такого
   равенства обещать нельзя: отдельно измеряем фактический transmitted
   Gram difference, per-query norm/angle, исходный source-code Gram.
6. Независимый HELD A source inventory 12 комбинаций (по 4 в каждом
   из трёх контекстов), одинаковый фиксированный W. Измеряем actual
   native event availability, response features, full-score hashes,
   CKA source geometry vs native feature geometry, signed ATP/ADO
   changes и спайки. Это не классификационная accuracy и не доказательство
   знания. No optimizer selection from HELD.
7. Predeclared gate: если <60% +/− pairs оба eventful, физический rank<8
   или source rank<6, отказ; sensitive должен превосходить stock,
   random, same-subspace sham и reverse по held CKA минимум на .02
   и не ухудшать event availability. Только если gate пройдён на
   **обоих** независимых seed12177/12183, допускается отдельное
   A3/B1 native language comparison (код `native_operator_transport_train.py`,
   fail closed, exact initial W digest проверяется). Без прохождения
   — отрицательный результат, не форсировать интеграцию.

Физические ATP/ADO — реальные внутренние состояния организма,
а не измеренные аппаратные джоули. Замеряется и signed delta
на первом token window, и signed whole-query delta. Spike count
не заменяет проверку фактической 516D feature geometry.

## Preflight 12173 — actual hook qualification

Только три прогона stock/plus/minus, без fitting или целевого токена.
6+6+6=18 действительных physical ticks. Exact W/state rollback и
CA3/pole/motor/prep parity. Все три eventful, каждый с **256 spikes**
(одинаковый total count), но все три действительные native 516D
feature hashes различны; все три полных raw logit hashes 50 257
также различны. Значит изменение физического направления может
влиять на распределение даже при том же суммарном числе спайков;
это не эквивалентно правильному ответу.

Receipt `native_evidence_transport_preflight_12173.json.xz`, snapshot
`native_evidence_source_transport_preflight_12173.json.xz` (source
capture during run with source mtime predating launch, not pre-run pin).
3/3 detached tests in `test_native_operator_transport.py`:
source/CAL Gram, isometry and same physical subspace sham, refusal
eventless/rank-deficient response, CKA invariant/constant-response
nonclaim. Эти три теста сами не физические.

## Независимая квалификация

Оба полных эксперимента запускаются в точном frozen package snapshot
`native_evidence_source_transport_12177_12183.json.xz` (pre-run SHA-256
и полный код по каждому собственному файлу). Source labels штатного
синтетического HKB bank — только исходные FIT/CAL наблюдения;
физическая sensitivity calibration не получает ни target label,
ни lexical answer ID. Результат ещё не зарегистрирован.
