# Межмодульные долги Ziwago: реестр и порядок закрытия

Дата: 2026-12-06. Источник: приложенная сводка оставшихся пунктов ревизий
F02–F28 / I05–I28. Это план диагностики и реализации, не утверждение, что
каждый пункт уже является дефектом. Сводка прямо говорит, что часть уравнений и
семантики не менялась без калибровки; этот принцип сохраняется.

## Как читать статусы

* **Открытая целостность** — есть риск смешения состояния, времени, владельцев
  или данных; сначала нужен контракт и регрессионная проверка.
* **Неизмеренная гипотеза** — код может соответствовать выбранному замыслу, но
  нет сравнения, позволяющего оправдать смену формулы или константы.
* **Неподключённый путь** — модуль или обученный параметр существует, но его
  causal path до рабочего потребителя не установлен.
* **Исторический тестовый долг** — старый отчёт о падениях надо повторить на
  текущей ревизии и классифицировать; старое падение само по себе не доказывает
  текущую поломку.
* **Осознанная граница** — не менять архитектуру, пока отдельный held-out тест не
  покажет пользу нового пути.

## Реестр незакрытых пунктов

### A. Целостность состояния, batch-изоляция и часы — первый приоритет

| Источник | Незакрытый вопрос | Что установить перед изменением |
|---|---|---|
| F02–F15 / F17–F18 / F21–F24 | Общие eligibility/trace состояния при `batch > 1`; принадлежность каждого следа одному примеру или группе | Схема владения traces и адресный тест: перестановка/удаление одного batch-примера не меняет состояние другого. Только после этого менять агрегацию. |
| F12, N15 | Общая ссылка на `USNeuronCfg` и влияние гомеостаза на селективность | Проверить aliasing конфигурации между зонами и одинаковый same-state input до/после независимого обновления. Проверить selectivity при активном гомеостазе, а не только норму активности. |
| I10/I11 F01/F03; I28 F01/F08 | Физические часы и event clocks; окна агрегатов смешиваются с полями последнего тика в `present()`; миграция рассинхронизированного snapshot | Зафиксировать единицы и владельцев часов, допустимую задержку каждого канала, migration policy. Проверить snapshot с clock mismatch и `dt > 1`; никаких неявных перескоков времени. |
| I10/I11 F03 | Пропуск elapsed time в recurrent Mesh/LagPLV и прогрев LagPLV | Задать time-step contract; показать траекторию на тех же входных событиях при разных интервалах и проверить warm-up отдельно от реального сигнала. |
| I10/I11 F03, I28 F11 | Прямой `life.tick()` не является транзакцией; ошибка может оставить частично обновлённый тик | Генерация теперь оборачивает всю операцию декодирования в snapshot/rollback. Прямой `tick()` и отдельная тренирующая волна остаются вне этой границы; для них отдельно выбрать undo journal или fail-stop/resume контракт. |
| Chemistry / I28 F15 | Два chemistry-флага имеют разные области действия; при chemistry actuation off часы могут расходиться | Нарисовать таблицу флаг → producer → receiver → state mutation; тестировать общий тик и независимые выключатели. |
| I05 / Chemistry | Общие batch-состояния в LFP, астроцитах, химии и интернейронах могут смешивать примеры | Задать batch-axis контракт каждому полю; тестировать те же примеры по отдельности и вместе, включая перестановку порядка. |
| I21 F20 | Внешний receipt можно повторно применить с тем же `decision_id` после rollback | Выбрать стабильный ID ветви/решения, который сохраняется при restore, но различает альтернативные ветви; затем добавить дедупликацию и migration test. |
| I15 spatial | Validator работает после восстановления, а preflight произвольного checkpoint до restore отсутствует | Добавить read-only preflight схемы/shape/clock/owner до материализации больших весов; результат должен объяснять каждую миграцию и отказ. |

**Почему это первым:** смешанное состояние делает последующие измерения химии,
спайков, сна и генерации недостоверными. Пока batch, время или rollback
неопределённы, калибровка численных эффектов преждевременна.

### B. Причинное подключение модулей и сохранность содержимого

| Источник | Открытый пункт | План закрытия |
|---|---|---|
| F02–F15 / F17–F18 / F21–F24 | `dwell`-кредит колонкам не имеет установленной временной атрибуции | Логировать на одном same-state dwell вход, активные колонки, eligibility, credit и изменившиеся строки по каждому tick; закрепить causal attribution тестом до изменения формулы. |
| F02–F15 / F17–F18 / F21–F24 | `branch_kernel` не сопоставлен с реальными дендритными ветвями | Сверить индексы/shape/receiver с `DendriticPlateauMatrixReadout` и колонками; проверять, что выбранная ветвь влияет только на соответствующий downstream response. |
| F02–F15 / F17–F18 / F21–F24 | Fast/slow резервуары и SI между ними | Проследить ownership, update path и направление переноса. Сначала сохранить отдельные нормы и provenance; тестировать один fast/slow эпизод до/после consolidation. Не сводить банки в одну матрицу. |
| F02–F15 / F17–F18 / F21–F24 | Межколоночное LTD асимметрично отсекается | Снять распределения до/после отсечения для обеих сторон и определить, является ли асимметрия багом или намеренным правилом. Менять только при нарушении контракта/измеримой деградации. |
| F13 F13/F16 | Replay credit и сохранение tags при нулевом переносе | Разделить события “replay был”, “кандидат оценён”, “передан ненулевой вес”, “tag сохранён”. Нулевой перенос не должен стирать происхождение/защиту эпизода. Проверить branch restore. |
| I13 F21/F22; I23 F10 | CA3 SWS sanitizer использует старый oracle; риск неверно удалить рабочие полюса | На одном и том же bank сравнить старый sanitizer oracle с текущим decoder reconstruction; отдельно показать false-positive удаления. До этого pruning-формулу не менять. |
| I23 F26 | Обученная `w_ba44_bridge` не включена в основной путь | Same-state `on/off` trace от bridge input до mesh context; абляция должна изолировать вклад от текущего синтаксического контекста. Если нет causal gain — не объявлять канал живым. |
| I13 / I23 | Нет валидированного правила допуска recurrent pattern к decoder; domain-tag и expert↔AST mapping не закреплены | Записать контракт токена/эксперта/домена и тестировать на реальных последовательностях с вложенными структурами; отказы классифицировать, а не обходить эвристикой. |
| I21 | Не замкнут путь proposal → commitment → execution → observed outcome → learning | Сначала определить, кто подтверждает фактический результат действия. До достоверного outcome не обучать обычный chat ticket искусственной reward и не блокировать текстовую генерацию отсутствием commitment. |
| I18 F19 | Карта ролей теряет confidence и альтернативы; provenance/domain signals не проходят из ontology discovery | Спроектировать versioned payload schema, сохранить alternatives/confidence/source, мигрировать старые records с явным `unknown`, не придумывая уверенность задним числом. |
| I18 F21 | Нет обратной подстановки декодированных токенов в retrieval cue | Сохранить как осознанную границу единственного mesh decoder. Переоткрывать только при held-out тесте, где сами decoder tokens улучшают retrieval без цикла само-подтверждения. |

### C. Калибровка химии, физиологии и критичности — без изменения формул до измерения

| Источник | Непроверенный эффект/неясный контракт | Минимальная диагностика |
|---|---|---|
| F03 | Тонический drive меняет ли различимость входных паттернов | Матched same-state test: silence / tonic / pattern input; measure baseline firing, input-conditioned decoding and false activation. |
| F07/F08 | Разные определения апикальной ошибки и цели обучения | Записать обе величины на одном sample/tick, доказать единицы, знак и recipient; проверить корреляцию с локальной weight update, не менять уравнение заранее. |
| F11 | Dense path и cold path могут различаться | Same-state, same-input pair; сравнить output, spike pattern и state deltas при полном и cold режиме. |
| I05 | PV-forward/k-WTA, насыщение проводимости, переключение сенсорного паттерна; VIP/SST topology; смысл E/I-метрик | Измерить impulse response, conductance saturation и смену входного паттерна. Утвердить семантику метрик отдельно. Не менять топологию по одной средней firing rate. |
| Astrocytes / ACL | Пространственное усреднение, saturation range, разные temporal gates forward/learning, batch mixing LFP/astro state; ACL range и действие `HARD` | На живых полях построить input→state→consumer curve и временную задержку; отдельно проверить каждый batch item. Значения диапазона не назначать по биологической аналогии. |
| Chemistry | Per-event chemistry для eligibility; matched baseline dynamics on/off; BDNF и непроверенные mediator paths | Same-state paired intervention: один вход/initial state, менять один медиатор/путь. Снимать eligibility, receiver parameter, downstream spikes/logits и durable deltas. |
| NO / 2-AG / H₂S | Геометрия/диффузия NO и max norm; 2-AG response to spikes; dormant sources; ejection reach/delivery; активный consumer H₂S; clocks при actuation off | Для каждого медиатора заполнить producer→transport→receptor/consumer→measured effect; начать с геометрии, достижимости и получателя. Если потребителя нет — это wiring debt, не повод менять концентрацию. |
| I10 F01–F03 | SOC detector может спутать finite-sample noise, periodicity и external trend с criticality | Null distributions на перемешанных/периодических/трендовых сериях; определить false positive rate и power до установки порога. |
| I10 | Зональные MR не подключены к production SOC, `local_sigma` эвристичен, sparse routing смешивает смену сети с динамикой популяции | Установить стабильную наблюдаемую популяцию и проверить MR same-state; отделить маршрутизацию от временного изменения сети. Затем решить, нужен ли MR в production SOC. |
| I10 | Relay gain сохраняет прежний уровень при потере оценки | Проверить stale gain на пропуске/NaN/пустой оценке и задать политику invalidation/fallback, согласованную с текущей динамикой; не закреплять произвольный decay. |
| I16 F15 | Сильное ослабление слабого TRN-сигнала может повредить сенсорную передачу | Сопоставить input SNR, relay spike/event rate и downstream decoding на обученном организме. Формульный эффект сам по себе не задаёт полезность. |
| I16 | T-type depletion при закрытом FO и отображение языкового события в HO evidence не установлены | Найти точку действия TRN/FO gating; отдельно определить проверяемое отображение language event→action evidence. Не открывать HO по аналогии. |
| I21 | Ignition threshold, amplitude reliability, production LFP, positional ownership, slots, broadcast scope/utility | Instrument same-state ignition sweep, проверить надежность амплитудного сигнала, владельца позиции и потребителей broadcast; LFP не объявлять production path без receiver. |
| I23 F01–F08, F10, F14–F19 | Семантика coincidence/SEM, связь памяти с обученным host, причинный учёт ослабляющих изменений, групповые абляции, цена/физиология сна, независимый ground truth и калибровка статистических детекторов | Для каждого F-пункта создать узкий probe с отрицательным контролем и независимым target; не сводить весь диапазон к одному «интеграционному» тесту. |
| I28 F01/F08/F11/F12/F15 | DA timing/provenance; оконные агрегаты против последнего тика; единоличный sleep-writer; широкое действие criticality gain; разная область chemistry flags | Выбрать владельцев и временные контракты; измерить вмешательство одного writer/flag на same-state snapshot. Не суммировать эти вопросы в «проверить химию». |

Отдельные ещё не измеренные данные F02–F15 / F17–F18 / F21–F24:
ось NO-поля и селективность N15 при активном гомеостазе включены в таблицы выше;
каждый результат должен иметь вход, state fingerprint и consumer metric.

### D. Память и происхождение эпизодов

| Источник | Открытый пункт | План закрытия |
|---|---|---|
| I18 | Случайные, необученные CA1 projections и бинарная novelty DA | Сначала измерить retrieval/rank по известным и held-out episodes; затем обучать/калибровать projection и novelty scale на отдельной calibration split, не на evaluation answers. |
| I18 | DHT lifecycle при вытеснении, unique engrams vs write events, batch CA3 averaging | Завести устойчивый episode ID и различить insert/update/replay; batch independence test; вывести eviction counters и stale-link behavior. |
| I18 | Амплитудная достоверность EC, ложные воспоминания | Парные perturbation-тесты и source provenance; отдельно false recall rate, confidence calibration и downstream impact. |
| I18 F06/F09 | SBC-VSA addressing и multiprobe не обоснованы oracle-измерениями | Сначала oracle retrieval baseline и совместимость адресов с существующим индексом; prototype только в изолированном режиме. |
| I18 F14/F22 | PPR candidates в Pool C и memory arbiter, управляющий генерацией, не имеют критерия admissibility | Определить eligibility contract, same-state on/off и held-out target rank/NLL; до калибровки не добавлять сырой episodic logits к decoder. |
| I18 F26/F27 | Амплитуда episodic cue и DA не калиброваны | На held-out prompt families оценить reliability отдельно от candidate entropy; cue gate воздействует только до Mesh. |
| F02–F15 / F17–F18 / F21–F24 | SI-связь между fast/slow резервуарами | Включить в раздел B: проверить, что именно передаётся, как сохраняются episode IDs/tags и что не переносятся ложные ссылки. |

### E. Тестовые долги и системная доказательность

1. Повторить исторические результаты отдельно: I10/I11 `test_v20_integration.py`
   с 6 failures / 65 passes; I13 — четыре старых v19-expectation failures.
   До повторного запуска они не являются текущей статистикой.
2. Классифицировать каждое падение как: реальная регрессия, устаревший контракт,
   missing fixture/data, или неполный vocabulary. Устаревший тест обновлять только
   вместе с объяснением нового контракта; не удалять assertion ради зелёного набора.
3. До полезной генерации нужны полноценные GPT-2 `vocab.json` и `merges.txt`,
   обученное/явно зафиксированное состояние и свободные запросы. В источнике
   отмечено, что полного словаря/merges не было и полный acceptance / checkpoint
   evaluation не запускались.
4. Для каждого механизма требовать producer, live caller, потребителя,
   измеримый эффект и phantom control. Нулевой/неизвестный результат фиксировать
   как `unmeasured`, а не `working`.

## Порядок реализации

### Фаза 1 — целостность и воспроизводимость

Закрыть раздел A: clocks, atomic `life.tick()`, batch isolation, config ownership,
branch/receipt identity и checkpoint preflight. Повторить старые падающие тесты и
переклассифицировать их. Ни формулы chemistry, ни pruning thresholds на этой
фазе не менять.

**Выход:** любой single/batch run имеет определённые часы и владельцев состояния;
исключение или restore не оставляет частично обновлённый организм.

### Фаза 2 — wiring и сохранность сигналов

Закрыть проверяемые пункты раздела B: dwell credit, branch→dendrite mapping,
fast/slow transfer, replay tags, BA44 bridge, domain/expert mapping и causal
feedback loop. Для каждого пути — source trace до exact consumer и выключатель,
который меняет только этот канал.

**Выход:** SHIPPED только у канала с ненулевым source, вызовом, consumer effect и
same-state phantom control.

### Фаза 3 — калибровочные приборы вместо догадок о формулах

Для раздела C создать matched-state probes, null controls, временные кривые и
достижимость рецепторов/потребителей. Сначала собрать данные; затем предложить
калибровку одной оси за итерацию. Не подгонять несколько медиаторов или E/I
параметров одновременно.

**Выход:** по каждой изменяемой формуле есть baseline, calibration split,
held-out split, целевая метрика и отрицательный контроль.

### Фаза 4 — память и калиброванное влияние на Mesh

Закрыть раздел D: provenance/episode IDs, CA1/CA3 validity, false memories,
confidence-preserving role map, calibrated cue admission. Сначала cues должны
изменять только Mesh pattern; выходной decoder остаётся единственным источником
token logits.

**Выход:** для каждого memory source известны recall качество, ошибки, confidence
и влияние на target rank/NLL без утечки evaluation target.

### Фаза 5 — поведенческая приёмка и обучение

Только после фаз 1–4: полный tokenizer/corpus contract, held-out generation,
память A→sleep→B→sleep, retention, действия с достоверным outcome и групповая
абляция. Длительное обучение до этих условий не является диагностикой wiring.

**Выход:** полезность генерации и модулей подтверждена не только кодом и unit
tests, но свободными запросами, удержанием знаний и сопоставимыми baseline.

## Критерии закрытия каждого долга

У пункта есть: (1) владелец и точный контракт; (2) воспроизводимый вход и initial
state fingerprint; (3) addressed test; (4) причинная метрика до/после; (5) статус
`fixed`, `intentional`, `unmeasured` или `blocked-by-data`; (6) ссылка на отчёт.
Не объединять несколько медиаторов, часов или модулей в одну широкую правку.

В этой сводке нет оснований честно дать календарную оценку: части требуют
отсутствующих данных, полного tokenizer и обученного организма. Практически
следует идти пятью фазами выше и планировать по одному узкому причинному пути за
итерацию.

## Ход Фазы 1

### 2026-12-06 — clock, batch и snapshot contracts

* Через `tools/limited_run.py` прогнаны `test_v20_integration.py`,
  `test_chemistry_review_regressions.py`, `test_volume_chemistry.py` и
  `test_v20_cortical_clock.py`: **97 passed**, peak **1.63 GB**, cap **6.84 GB**;
  лог — `logs/phase1_targeted_after_01_20261206.log`.
* В первом baseline один тест не прошёл: он сравнивал несколько прямых
  `life.tick()` с `life.present()`. Это разные маршруты: `present()` удерживает
  выбранную awake-экспертную группу на dwell-окне. Тест исправлен так, чтобы
  сравнивать одинаковый публичный `present()` до и после restore. Product state
  machine не менялся по этому результату.
* В `test_v20_integration.py` добавлен контракт: single-organism `life.tick()`
  отвергает вход `[B, n_input]` до изменения runtime state. Одно поле организма
  не должно молча трактовать несколько траекторий как одну.
* Отдельно прогнаны синаптические, dendritic и cortical-column batch проверки:
  `test_v2_core_neuron_synapse_contracts.py`,
  `test_v2_synaptic_transmission_audit.py`,
  `test_v2_neuron_dendritic_audit.py`,
  `test_v22_column_logic_regressions.py`: **43 passed**, peak **1.60 GB**, cap
  **6.84 GB**; лог — `logs/phase1_batch_contracts_20261206.log`.
* Текущие тесты подтверждают within-example coincidence и отсутствие
  cross-example ложного совпадения в проверенных синаптических путях, а также
  независимость batch-mask/readout контрактов. При этом persistent eligibility
  matrix остаётся общей для обучаемой общей матрицы весов. Отдельная семантика
  полностью независимых организмов в batch не реализована и не должна
  подразумеваться этими тестами.
* Runtime clocks и evaluation rollback выдержали этот адресный набор. Из-за
  `PytestCacheWarning` (`WinError 183` при создании `.pytest_cache`) остаётся
  предупреждение инфраструктуры pytest; оно не было причиной отказа.
* **Остаётся открытым для прямого API:** исключение в середине
  `IntegratedOrganism.tick()` может возникнуть после `chemistry.advance()` и
  других мутаций. Прямой `life.tick()` не объявляется атомарным. Генератор не
  копирует состояние на каждый физический тик: одна транзакция охватывает весь
  `pure_neural_generate_response()`.
* Адресный failure-injection probe подтвердил этот риск: исключение в
  `_update_limbic()` после химического и таламического обновления дало
  `chemistry.tick 0→1`, `cortex.global_clock_tick 0→0`, и изменённый
  `action_context`; лог — `logs/phase1_tick_exception_probe_20261206.log`, probe —
  `tools/probes/phase1_life_tick_failure_probe.py`. Это текущий подтверждённый
  блокер Фазы 1, не предположение.
* Обычный `pure_neural_generate_response()` теперь является транзакцией
  генерации: explicit user teaching коммитится до декодирования как отдельная
  обучающая операция; после этого failure возвращает динамическое состояние,
  RNG, dialogue history и root-level generation telemetry к снимку перед
  декодером. Успешный ответ сохраняет выбранную ветвь и её состояние для
  следующего хода. Это не read-only evaluation и не атомарность прямого
  `life.tick()`; внешняя обвязка `assistant.chat()` после возврата генератора
  пока не охвачена транзакцией.
* Failure-injection в late decode после `life.present()` обнаружил новые
  динамические поля, отсутствовавшие в branch snapshot: CA3 ACh-кэш, SON AST
  prediction, causal-check counters миниколонки, локальную column telemetry и
  removal telemetry пирамидального нейрона. Эти пути добавлены в selective
  runtime snapshot; regression сравнивает полный runtime до/после сбоя и
  проверяет, что успешная генерация оставляет продвижение clock. Тесты:
  `test_generation_transaction_rolls_back_late_failure` и
  `test_successful_generation_transaction_keeps_runtime_changes`; оба прошли,
  лог — `logs/phase1_generation_transaction_regression_20261206_g.log`.
* Проверка clock migration, `dt_ms`, интеграции, beam и checkpoint identity:
  `test_v20_integration.py`, `test_v20_cortical_clock.py`,
  `test_v22_beam_state_isolation.py`, `test_v22_checkpoint_memory.py`,
  `test_v22_restore_chemistry_migration.py`: **114 passed**, включая 9
  параметризованных подслучаев; peak **1.64 GB**, cap **6.22 GB**; лог —
  `logs/phase1_clock_migration_closure_20261206.log`. Clock mismatch при legacy
  restore теперь покрыт проверкой, что миграция берёт `chemistry.tick` и
  сообщает `clock_sync`; `step(dt_ms=3)` продвигает оба владельца ровно на три.
  Это не делает сырой `tick()` транзакционным.
* После расширения dynamic snapshot связанные проверки интеграции, clocks и
  beam isolation: **98 passed**, **3 subtests passed**, peak **1.64 GB**, cap
  **6.41 GB**; лог —
  `logs/phase1_generation_transaction_related_tests_20261206_c.log`. Первый
  запуск не смог создать pytest `tmp_path` из-за `WinError 5` под системным
  temp, поэтому повтор выполнен с `--basetemp` внутри workspace.
* Production write-guard probe выполнен через ограничитель: один `present_fast`
  внутри `assistant.evaluation_context()` завершился без detected mutation или
  rollback failure; после выхода `chemistry.time_ms=0`, то есть evaluation
  восстановил runtime. На свежем необученном организме выбранные зоны `[9, 1]`
  дали **0 spikes** — это проверка транзакционного wiring, не оценка спайковой
  живости обученной модели. Лог — `logs/phase1_eval_write_guard_probe_20261206.log`.
* Адресные проверки запрета durable weight updates и evaluation rollback
  (`test_p0_homeostatic_plasticity.py` + evaluation cases в
  `test_v22_beam_state_isolation.py`): **5 passed**, peak **1.62 GB**, cap
  **5.13 GB**; лог — `logs/phase1_homeostatic_eval_guard_20261206.log`.
* Контрольный generation/beam profile на `tiny_untrained_no_checkpoint`:
  greedy `beam_width=1, branch_factor=1` — **0.601 с**, 4 токена;
  `beam_width=3, branch_factor=2` — **1.260 с**, 4 токена. Обе успешные
  генерации сохранили по **18 chemistry/cortex ticks**. В первом случае было
  6 export и 6 restore вызовов dynamic snapshot, во втором — 11 export и 20
  restore; `token_distribution` занял 0.415/0.931 с. Единственный generation
  transaction snapshot занял 0.040/0.004 с в этих двух случаях.
  Профиль — `tools/probes/phase1_generation_runtime_profile.py`, лог —
  `logs/phase1_generation_runtime_profile_20261206_d.log`. Это измеряет только
  стоимость маленького не обученного fixture: число токенов принудительно
  ограничено budget, поэтому ни качество, ни EOS, ни скорость обученной модели
  этим замером не подтверждаются.
* Соседний API regression набор (`test_v19_spiking_language.py`,
  `test_v25_dialogue_generalization_contracts.py`,
  `test_flat_optimization_transplants.py`) дал **49 passed, 3 failed, 27
  subtests passed**; лог — `logs/phase1_generation_api_regressions_20261206.log`.
  Три отказа не вызваны generation transaction: два — прямые тесты
  `SpikingLanguageLoop` (ablation score effect и удалённый параметр
  `auxiliary_logits`), третий — обученный tiny checkpoint выдал пустой ответ
  с `no_mesh_event`. Сравнение public wrapper и прямого внутреннего декодера
  воспроизводит один и тот же пустой ответ. В этом кейсе telemetry была:
  `last_spike_nonzero=False`, `last_raw_spike_norm=0.027664`,
  `last_feature_norm=0.0`, `total_updates=5`. Следующая полезная диагностика —
  один токен от pre-threshold drive до spike population, feature vector и
  `no_mesh_event`, прежде чем менять пороги или обучающий сигнал.
* Disk/RAM evaluation backup сравнен в одном runtime при одинаковом состоянии:
  disk no-op **6.664 с**, RAM-copy no-op **5.014 с**; RAM-вариант сэкономил
  **1.65 с**, при этом общий Job peak прогона составил **6.58 GB** при cap
  **7.45 GB**. Отдельная forced-write проверка RAM-backup обнаружила изменение
  large sentinel и восстановила значение за **5.181 с**. Это прототип, не
  production-путь; разницу скорости надо перепроверять на реальном evaluation
  workload. Пробы: `tools/probes/phase1_branch_state_baseline.py`,
  `tools/probes/phase1_evaluation_backup_strategy.py`; логи:
  `logs/phase1_runtime_cost_baseline_breakdown_20261206.log`,
  `logs/phase1_eval_memory_backup_probe_20261206_b.log`.
* После обновления устаревших тестовых контрактов отдельно прошли
  `test_flat_optimization_transplants.py`, `test_scco00_streamer_cursors.py`,
  `test_p0_channel_harness.py`: **45 passed**, peak **1.64 GB**, cap **6.84 GB**;
  лог — `logs/flat_transplant_regressions_verified_20261206.log`. Обновлённые
  assistant fixtures теперь предоставляют `extract_user_name_declaration()`;
  history regression проверяет observed-turn recall, а не требует выдавать
  quarantined authority record за источник беседы.
