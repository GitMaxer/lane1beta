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
ни lexical answer ID. Оба прогона завершены, exact fixed-W rollback. Незавершённый
технический restart 12177 до первой завершённой физической CAL
receipt сохранён отдельно: наблюдаемая chemistry mean должна
браться из actual torch boundary receipt, а не воспроизводиться
через float64 NumPy mean (это могло нарушить точный numerical replay).
Из этого restart не засчитываются физические такты.

| Показатель | 12177 | 12183 |
|---|---:|---:|
| Реальные CAL stock + ± contrasts ticks | 2340 | 2340 |
| Реальные HELD validation ticks | 360 | 360 |
| Всего actual physical ticks | 2700 | 2700 |
| Обе ветки пары eventful | 192/192 | 192/192 |
| Physical response rank /32 | 32 | 32 |
| Source resonance rank /24 | 24 | 20 |
| Feature hash plus ≠ minus | 192/192 | 192/192 |
| Full raw score hash plus ≠ minus | 192/192 | 192/192 |
| Native raw winner plus ≠ minus | 143/192 | 183/192 |
| Суммарный spike count на **каждом** ± rollout | 256 | 256 |
| CAL source/presented Gram error max | 5.55e−16 | 6.66e−16 |

Итого **5 400 настоящих physical ticks** (плюс 18 preflight).
768 actual ± rollouts с одинаковым total spike count256, но во
всех 384 ± парах различны actual SLL feature и full-vocabulary
score hash. В 326/384 изменился конкретный raw winner; target
labels не существовали в физической calibration панели. Это
сильная причинная демонстрация зависимости от направления,
не доказательство улучшенного языка. На каждом seed фактическое
пересечение CAL роль-BPE IDs и source-role BPE IDs =0.
Нативный проектор и весь owner state побитово восстановлены.

### Математическая цель и actual HELD

Целевая CAL covariance sensitivity, stock не участвует:

| Lift | 12177 | 12183 |
|---|---:|---:|
| Random | .184745 | .147433 |
| Sensitive aligned | **.344844** | **.298072** |
| Same sensitive subspace sham | .225489 | .173730 |
| Reverse sensitivity | .133903 | .102854 |

Искомый математический критерий успешно максимизирован независимо
(примерно 1.87× и 2.02× random), однако actual native-feature
geometry на независимых HELD комбинациях не следует из него.

| Actual HELD, CKA source/native | 12177 | 12183 |
|---|---:|---:|
| Stock | .652637 | .589028 |
| Random isometric | .715666 | .672027 |
| Sensitive aligned | **.732956** | .657216 |
| Same-subspace sham | .732273 | .654283 |
| Reverse sensitivity | .697801 | **.672080** |

Все пять arms на обоих seed: 12/12 actual events, 12/12 unique
native feature and full-score hashes, mean spike count=256
и 72 physical ticks. Aligned lift на12177 превосходит random только
на .01729 и matched sham только на .00068 (< заранее требуемой .02).
На12183 уступает random и reverse. **Оба gate FAIL.** Поэтому
conditional native A→B training этих lifts **не запущен**;
не интегрировать sensitivity alignment как доказанное улучшение.
Это информативный отрицательный результат, не неисправность источника.

Actual HELD source-code Gram errors всех lifts <=7.78e−16,
каждый admitted 12/12 с error нормы и cosine <=2.23e−16.
CA3/pole/motor/prep byte parity на всех HELD queries, full raw
score hashes меняются 12/12 vs stock для всех ненулевых maps.
При этом whole HELD **transmitted** Gram не совпадает — максимальная
разница относительно random .0905 на12177 и .1006 на12183;
общий CAL tangent не гарантирует HELD physical Gram.
Strong specific sham сохраняет весь calibrated sensitive subspace и
source Gram, не подменяет информацию; его близкий CKA опровергает
специфичность covariance alignment.

Signed physiological changes в token window median ATP примерно
−.016976 (12177) /−.017163 (12183), ADO +.033791/+ .034160, различия
между lifts на порядке 10⁻⁷–10⁻⁶; whole-query ATP −.018005/−.018194.
Не считать эти величины измеренной аппаратной энергией. Они показывают,
что CKA результат не вызван простым изменением total spike count
или большим scalar metabolic dose.

### Дополнительная post-hoc локализация: геометрия причинного приращения

Без новых физических прогонов, на тех же HELD логах: stock response
вычитается из ответа с ненулевым резонансом **того же** query и owner.
CKA источника и causal delta feature отделяет новое влияние HKB от
базовой stock source geometry. Это вторичный анализ после
предварительно зарегистрированного результата, не замена failed gate.

| Lift | input delta CKA 12177 | feature delta CKA | input delta CKA 12183 | feature delta CKA |
|---|---:|---:|---:|---:|
| Random | .9744 | **.9376** | .9856 | .9356 |
| Sensitive | .9734 | .9249 | .9863 | .8689 |
| Same subspace sham | .9676 | .9072 | .9874 | .8797 |
| Reverse | .9719 | .9050 | .9859 | **.9521** |

Даже causal source perturbation довольно хорошо сохраняет геометрию
при прохождении нативного pristine контура; max-sensitivity alignment
не приносит specificity и на 12183 ухудшает delta geometry. Это не
противоречит contraction в обученном/рекуррентном Mesh/L5, который
требует отдельного измерения. Результат мотивирует новую objective
равномерного **physical pullback metric**, а не maximizing gain.
Сохранено в native_evidence_transport_secondary_delta.json.

### Вывод и следующий тест

Повышать чувствительность native SLL к вариациям входа (max
trace) недостаточно для сохранения конкретной source geometry.
Следующий концептуальный кандидат: **balanced physical metric** —
выбор изометрического подпространства с более равномерным
собственным спектром, либо явно обратимая ограниченная компенсация
измеренной кривизны (не default, separate singular-matched sham),
с новым независимым CAL/HELD протоколом. Это другая цель:
минимизация искажений метрики, а не максимизация возбуждения.
Повторно выбирать basis из неудачных HELD результатов запрещено.

Полные lossless receipts:
native_evidence_transport_12177.json.xz,
native_evidence_transport_12183.json.xz,
агрегат native_evidence_transport_summary.json. Source snapshot
native_evidence_source_transport_12177_12183.json.xz привязан к
SHA каждого файла в обоих прогонах. Actual tick total этой серии
=5 418 (5 400 qualification +18 preflight), отдельно от
47 217 native-language ticks и 1 200 speed ticks в NATIVE_REPORT.
