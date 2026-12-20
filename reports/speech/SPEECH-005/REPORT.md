# SPEECH-005 — причинная диагностика runtime, весов и маршрутов

**Статус:** `PARTIAL — для архитектурной оценки; не приёмка восстановления речи`.  
**Профиль:** tiny synthetic fixture SPEECH-002, CPU, два seed, checkpoint не загружался и не сохранялся. Refractory-Aware Adaptive Dwell оставался выключенным по умолчанию. Production-код, checkpoint, физиологические уравнения и правила пластичности не менялись.

## Результат в одном абзаце

Наиболее сильное причинное свидетельство — **runtime-состояние после обучения, а не только обновлённые веса, подавляет доступность события декодеру**: на C48 замена W0 на W48 не вернула eventful позиции ни на одном из 4 запросов, 2 seed и common/native RNG arms (0/24 content positions во всех ветвях с S48); на S0 те же запросы сохраняли по одной eventful content позиции, а W48 улучшил ранг/NLL этой позиции, но не дал ни одного top-1 ответа. Это указывает на пакет динамического состояния как достаточную причину потери событий в этом tiny fixture; эксперимент не выделяет отдельную переменную состояния и не доказывает её обратимость. Отдельно обнаружено реальное расхождение маршрутов train и teacher-forced **до подготовки запроса**: одинаковы `q_vec`, веса и RNG, но различаются runtime fingerprint, `life_training_active` и `da_phasic`; парный flag-control менял raster на C0, но не на C48. Следовательно, маршрутный дефект подтверждён как источник неэквивалентности, но не как единственная причина C48 молчания. Полезная речь не восстановлена.

## Объём и повторяемость

| Проверка | Результат |
|---|---|
| A. C0/C24/C48, два seed, 48 попыток | Все anchors построены; 16 waves × 3 позиции на seed; 24 и 23 supervised updates. C0 runtime exact-match с S004. C24/C48 выбранные weight fingerprints совпадают с S004 OFF, полные runtime fingerprints — нет. |
| B. Train / teacher-forced / free-run parity | First observed divergence локализован на границе входа в `_prepare_language_query`; причинная развязка отдельных state fields неполна. Exact low-level replay воспроизводим. |
| C. State × Weights | 20 ветвей на seed (A–E × четыре пары), все rollback fingerprints прошли; главный эффект виден на общей eventful позиции. |
| D. Естественное восстановление | `NOT_RUN_RESOURCE_BUDGET`; физиология не сбрасывалась. |
| E. Полезность настоящих признаков | C0 — только описательный ridge probe на 2 train / 2 held-out eventful examples, held-out accuracy 0/2 на обоих seed; C48 — `BLOCKED_EVENT_COVERAGE` (0 eventful train и 0 held-out). Это слишком мало для общего вывода о представлении. |
| F. `first_valid_event_tick` telemetry | Production-патч и regression test не запускались. Статически виден путь без `None`-guard на строках 362–367 `ziwago/organism/integrated.py`; считать исправленным или экспериментально подтверждённым нельзя. |

## A — anchors и качество воспроизведения SPEECH-004

Обе независимые инициализации дали 48/48 попыток, все 16 waves и anchors C0/C24/C48. Применён тот же tiny train fixture; n-gram, TDR, recovery extra windows и новый dwell continuation были выключены. На seed `20261207` до обучения выполнены два OFF-only S004 baseline evaluation replay; их rollback hashes совпали.

Сверка с принятым SPEECH-004 arm:

| Anchor | Runtime fingerprint совпал | Выбранные weights совпали |
|---|---:|---:|
| C0 | 2/2 seed | 2/2 seed |
| C24 | 0/2 | 2/2 |
| C48 | 0/2 | 2/2 |

Это важная граница интерпретации: веса и стартовый организм воспроизводятся, но промежуточный/конечный **полный dynamic state** не воспроизводится. Поэтому ветви A–E причинно согласованы внутри каждого нового запуска (снимки, исходники ветви и RNG проверялись до/после), однако эти state anchors нельзя называть exact replay сохранённых SPEECH-004 runtime checkpoints. В пакет включены оба S004 raw result для аудита расхождения.

## B — route parity и первое наблюдаемое расхождение

На одном held-out prompt на seed и позицию 0 `q_vec` одинаков: hash совпал между train route и teacher-forced route. Совпали также selected-weight и RNG hashes непосредственно перед компонентом. При этом state уже различался **до `_prepare_language_query`**. Сравнение сохранённых физиологических leafs показало ровно два различия:

| Anchor | `life_training_active` train → eval | `chemistry.state.da_phasic` train → eval |
|---|---|---|
| C0, оба seed | `true → false` | `0.05 → 0.0` |
| C48, оба seed | `true → false` | `0.2018618 → 0.1798554` |

На forward route различаются и параметры представления: trainer задаёт `cortical_learning=true`, `hippocampal_learning=false`, `plastic_override=true`, `dwell_value_signal=1`; teacher-forced helper использует `cortical_learning=false`, `plastic_override=false`, `hippocampal_learning_override=None`, а `dwell_value_signal` был `0` на C0 и `1` на C48. В C0 это дало 4 фактических present ticks на train route против 1 на teacher-forced route; на C48 оба пути дали 4. Teacher-forced дополнительно явно отключает hippo pool/TDR и auxiliary heads и передаёт decoder vocabulary; trainer использует defaults. Полный список аргументов сохранён в `first_divergence.json` и сырых трассах.

Контроли: повтор low-level primitive с одинаковым snapshot/RNG дал точное совпадение входа, результата и post-state. Переключение только `cortical_learning` изменило hash spike raster на C0, но не на C48. Harness не сопоставил численные logits корректно: при `include_auxiliary_heads=true` выход называется `spiking`, а диагностический код искал `mesh_decoder`. Поэтому logit-эффект не заявляется. Первое расхождение между обёртками уже находится на их входе; чтобы назвать его породившую операцию, требуется повторить wrappers из одного точного snapshot и развязать флаги по одному.

Собственные route результаты также слабы: на C0 eventful была 1/3 content positions на seed; C48 — 0/3. Free-run на этих двух prompt дал пустой ответ на C0; на C48 один seed остановился на EOS без content, второй вывел один токен `[2]` и EOS. Это не полезная генерация.

## C — crossed State × Weights

На каждый seed: 4 заданные пары (`tr_8_9`, `tr_9_8`, `ho_8_9_10`, `ho_10_9_8`) × пять arms: A=`W0/S0`, B=`W48/S0`, C=`W0/S48`, D=`W48/S48`, E=`W48/S48` с native RNG. Всего 40 branch evals. Каждая ветвь восстановила исходный state, selected weights, physiology и RNG; до/после-контроль прошёл.

На S0 A и B имели одинаковую event coverage: 1 scored content position из 2 для train и из 3 для held-out. На этой общей позиции W48 сдвинул NLL примерно на `−0.34…−0.43` и улучшил rank (в большинстве пар `4/5 → 3`, в одной train паре seed 20261207 `15 → 2`); **top-1 остался неверным во всех 8 парных scored строках**. Это измеримый, но недостаточный вклад синаптических обновлений.

При S48 все C/D/E ветви дали 0 eventful content positions (0/24 суммарно по двум seed и четырём парам на каждый из C, D и E); NLL/rank там `null`, а не ноль. Следовательно, W48 не спасает event production при S48, и смена RNG в проверенной S48 ветви тоже не вернула его. Сравнение указывает на динамический state bundle как доминирующий непосредственный барьер в данном fixture; оно не различает накопление Ca/AHP, мембранное состояние, метаболизм, химию и другие динамические следы.

На C48 до query у обоих seed Ca среднее около `7.05–7.06`, ATP около `0.936`, soma-to-effective-threshold gap около `1.04–1.18`, метаболическая проводимость около `0.054`; C0 имел Ca около `0.998`, ATP около `0.996`, gap около `6.38`, метаболическую проводимость около `0.0033`. Это корреляция с anchor, не изолированное доказательство причинности какого-либо отдельного физиологического члена. На C0 одновременно наблюдался сильный тормозный current/GABA; на C48 — нулевой измеренный inhibitory current, так что итог нельзя объяснять одним ростом GABA.

## E — информационная полезность признаков

На C0 получилось по 2 eventful train и 2 eventful held-out признака на seed (`[2,516]` train feature matrix; centered rank 1). Frozen one-hot ridge предсказал held-out `0/2` на каждом seed; majority baseline также `0/2`, uniform reference `1/2`; текущий decoder top-1 `0/2`, rank target `4` или `5`. Вывод: на доступных примерах текущие признаки и decoder не показывают полезного held-out выбора. Из-за четырёх событий на seed и синтетического корпуса это диагностический сигнал, не оценка масштаба речи. C48 feature probe заблокирован отсутствием событий, не считается отрицательным тестом признаков.

## Причинное заключение и следующий кандидат

Самый сильный непосредственный блокер получения полезной речи в tiny-прогоне — **потеря декодируемого события на динамическом runtime-state C48**; обновлённые веса улучшают локальный target rank на здоровом S0, но не возвращают события при S48. Поверх этого есть train/eval route mismatch, который меняет физиологическую точку входа и число ticks, а при C0 причинно меняет spike raster. Поэтому имеющиеся данные не оправдывают настройку weights или увеличение dwell maximum.

**Следующий архитектурный кандидат для проверки (не применён): общий контракт физического forward/dwell для обучения и генерации, где обе траектории выполняют одинаковую подготовку контекста и физические ticks, а флаг локального credit/update не меняет этот forward.** До фикса сначала нужен один exact-snapshot route replay с раздельным toggle `life_training_active`, `da_phasic`, `plastic_override` и `dwell_value_signal`, исправленным сопоставлением Mesh-output key и тем же pre-token `x`. Если route mismatch после выравнивания не объясняет C48 silence, следующий отдельный шаг — D: естественная recovery trajectory. Сейчас D не выполнен, значит нельзя заявлять, что текущий физиологический state обратим или что конкретный homeostasis член нужно менять.

**Статус принятия:** A — воспроизведены anchors, но C24/C48 runtime drift; B — first observed divergence установлен, причинный trigger wrappers unresolved; C — paired crossover выполнен, сильный state main effect внутри tiny fixture; D — NOT RUN; E — малый отрицательный/недостаточный probe; F — static candidate only. Общий gate: `PARTIAL`, не `PASS`.

## Ресурсный аудит и отклонения протокола

Все дочерние прогоны запускались последовательно через `tools/limited_run.py`; четыре запуска завершили полезную работу, пять завершились ошибкой (два при выделении памяти/Torch, один harness API mismatch, два при сериализации под лимитом памяти). Успешные seed jobs заняли примерно `35.36–43.85 s`, peak RAM `1.72–1.73 GB` при фактическом cap `1.96–2.08 GB`; CPU cap был 40%. Никакой полный checkpoint не восстанавливался.

**Существенное нарушение:** было 9 запусков `limited_run`, тогда как SPEECH-005 ограничивал максимум восемью. Это произошло из-за повторных диагностических попыток после ошибок harness/сериализации. Это наша ошибка; результат поэтому `PARTIAL`, а оставшиеся приоритеты D/F не запускались. Свободный RAM percentage в первой попытке был 40%, в последующих логах — 45%; это тоже явно отражено в логах. Не было запусков после выявления девятого старта.

## Защита production

Production paths из исходного manifest сверены до/после: hash не менялся. Checkpoint не загружался, не перезаписывался и не сохранялся; состояние tiny organism жило только в RAM. В архиве отсутствуют `.pt`, `.pth`, `.ckpt` и `.safetensors`. Ветка SPEECH-004 Refractory-Aware Adaptive Dwell остаётся default OFF. Долгосрочное обучение, естественное восстановление и полный organismo evaluation не выполнялись.

## Состав доказательств

- `first_divergence.json` — route-entry hashes, physiologic leaf differences, arguments и границы причинного вывода.
- `crossed_state_weights.jsonl` — все 40 парных arms, content/EOS раздельно, rollback.
- `metrics.csv` — событие, scoring support, rank/NLL/top-1 с явными null для eventless позиций.
- `anchor_manifests.json`, `feature_probe.json`, `rest_curve.jsonl`, `dataset_manifest.json`.
- Raw JSON обеих завершённых seed runs, S004 baseline raw JSON, harness, fixture/data source, before/after hashes/status и девять resource logs.
- `manifest.json` перечисляет SHA-256 каждого файла в evidence tree.

Архив: `reports/speech/SPEECH-005_evidence.zip`. CRC проверен; checkpoint members: 0.
