# SPEECH-021 — инженерное решение

**Результат:** event-clock alignment сработал на одном seed; свободная BPE-генерация полезной речи не восстановлена. Получено причинное свидетельство, что основное препятствие находится в представлении/декодировании содержания, а не в задержке EOS или в несовпадении teacher-forced и free-run признаков на одинаковом префиксе.

## Решение для следующего этапа

1. **Оставить `recovery3` диагностической настройкой времени**: она использует существующие ограниченные продолжения dwell, не меняет физиологию и дала свежий zonal source для всех 16/16 целевых шагов на seed `20263501`. `release` без recovery ничего не улучшил.
2. **Для дальнейшего лабораторного readout брать весь текущий token span**, включая реально исполненные тихие recovery-тиктоки. На held-out/reserved это лучше production-returned dwell. Межтокенную историю испытывать только с её собственным обученным head; передача history-признака в dwell-head ухудшила результат.
3. **Не считать это готовой генерацией и не включать recovery в production по результату этой малой пробы.** Восьми фраз и двух синтетических глаголов недостаточно для обобщения на язык.
4. **Следующий архитектурный узел — селективность зонального спайкового кода и его передача SLL.** В текущей пробе все eventful зональные raster-паттерны совпали побитово, а в production `SpikingLanguageLoop.cortical_features()` использует усреднённый `mesh_activity` как содержание; `spikes_by_zone` считает для телеметрии/гейта, но не декодирует его паттерн. До обучения/тюнинга головы следует найти первый upstream-этап, на котором разные входы дают один и тот же растровый код.
5. **Следующий эксперимент должен быть узким и парным:** записать raster/activity/winner/source до и после Mesh для тех же 2×32 случаев; посчитать уникальные кодовые паттерны и target-conditioned separability; только если в zonal событиях есть различимый сигнал — испытать один lab-only temporal event-feature путь через существующий единственный SLL decoder и train-only W. Не менять мембранные пороги, refractory или физиологию.

## Что показал временной контур

| Условие | Свежие шаги | Покрытие токенов | Физические тики | Причина отсутствия события |
|---|---:|---|---:|---|
| S020 raw, seed `20263501` | 8/32 | все события на response position 1, `tick_id=4` | один кадр на попытку | в старых данных raster не сохранён |
| S021 `baseline` | 4/16 | только `read`/`write` (`1100`, `3551`) | 16 | 12 `no_spike` |
| S021 `release` | 4/16 | те же два глагола | 16 | совпал с baseline |
| S021 `recovery3` | 16/16 | все шесть BPE ID: `.`, `I`, `We`, `read`, `write`, EOS | 44, в среднем 2.75 на target | выбрана политикой как минимальная полная поддержка |

В S020 событие было привязано не к словам как таковым, а к одному физическому моменту: на всех восьми фразах с событием это `position=1` и кадр 4. В S021 baseline/release воспроизвели только глагольные события. Продолжение dwell уже имеющимся `mesh_recovery_extra_windows` восстановило свежий источник для subject, verb, punctuation и EOS без повторного token onset. Отдельная `release_fast_spike_adaptation()` перед запросом не изменила число событий.

В сырых no-spike кадрах сумма по валидным refractory probes дала:

- baseline/release: `supra_count=584`, `refractory_blocked_supra_count=584`, `refractory_expiring_supra_count=512`, `metabolic_blocked_supra_count=0`, `emitted_supra_count=0`;
- recovery3: `supra_count=1240`, `refractory_blocked_supra_count=1240`, `refractory_expiring_supra_count=1024`, `metabolic_blocked_supra_count=0`, `emitted_supra_count=0`.

Классификатор raw traces дал только `no_spike` и `selected`; кадров, где спайк был, но не прошёл qualification, либо qualified winner проиграл конкуренцию, не найдено. На no-spike кадрах refractory counters объясняют блокировку сверхпороговых клеток; метаболический блок не наблюдался. Успешные кадры содержали qualified zone winners и ненулевой final Mesh source. Поэтому минимальный подтверждённый fix временной доступности — продолжать тот же dwell по существующему ограниченному recovery-пути, а не менять физиологические константы.

## Свободная генерация и место потери содержания

Capture на seed `20263501` дал свежий источник на всех train `32/32`, held-out `16/16` и reserved `16/16` позициях; поддержаны все шесть целевых ID. Оценка ниже — train-only ridge head, метрики условны на событие; в этих двух split все 16 строк имели событие.

| Readout | Held-out top-1 / NLL | Reserved top-1 / NLL |
|---|---:|---:|
| dwell → dwell | 8/16 · 1.767918 | 8/16 · 1.767169 |
| span → span | 10/16 · 1.651478 | 12/16 · 1.650803 |
| history → dwell | 6/16 · 1.775533 | 5/16 · 1.775171 |
| history → history | 11/16 · 1.638890 | 12/16 · 1.638586 |

Восемь фраз на split — малая диагностическая выборка; разница NLL не является доказательством языкового обобщения. `span` использует все текущие физические кадры. `history` добавляет более ранние token frames только при коротком span. Смешанный `history → dwell` оказался хуже обоих согласованных span/history heads.

Свободные режимы прошли весь цикл до EOS, но **точное совпадение полного BPE-ответа — 0/4 для каждого режима на каждом split**. EOS был получен в 16/16 генерациях каждого split; EOS здесь не причина отказа.

| Arm | Held-out outputs | Reserved outputs |
|---|---|---|
| dwell → dwell | `.`, `.`, `.`, `.` | `.`, `.`, `.`, `.` |
| span → span | ` We.`, ` We..`, ` I.`, ` We..` | ` I.`, ` We.`, ` I.`, ` We.` |
| history → dwell | `..`, `..`, `.`, `...` | `.`, `..`, `..`, `..` |
| history → history | ` We.`, ` We.`, ` I.`, ` We...` | ` I.`, ` We.`, ` I.`, ` We.` |

Субъект иногда сохраняется, предикат `read`/`write` не появляется; decoder уходит в точку и EOS. Первый ответный токен у span/history-history частично различается по prompt, значит весь путь не стал константным. Однако на teacher-forced позиции глагола target **не top-1 ни на одном из восьми train-примеров**; на held-out и reserved это также 0/4. У span target margin на verb-позиции около `−0.165` против лучшего класса. Ошибка уже присутствует при gold-prefix supervision и, следовательно, не объясняется только накопленным free-run prefix drift.

Проверка одинаковых префиксов подтверждена независимым rescore: для всех 4–8 сравнимых token steps на arm/split feature L2 между free-run и teacher-forced равен `0.0`, target rank совпадает. Это исключает маршрутный дрейф на этих совпадающих префиксах; когда модель уже выдала другой токен, префиксы закономерно расходятся.

Первый наблюдаемый резкий коллапс разнообразия — **зональный binary raster**. Для каждого target position во train/held-out/reserved все eventful frames имели единственный уникальный raster с активностью `100%`; на первых token spans соседние кадры были `0%` и затем `100%`, и растровое расстояние между prompts было нулевым. Analog activity и final-source/winner сигналы всё же немного различались; этого хватило на часть subject решений, но не на verbs.

Это согласуется с фактическим production-контрактом [spiking_language.py](../../../ziwago/cortex/spiking_language.py#L120): `cortical_features()` усредняет `mesh_activity` по batch/популяции, считает `spikes_by_zone` для spike counter, а final-source trace применяет как event gate; затем Mesh activity проходит encoder, temporal bins и единственный `w_projector`. Паттерн зональных спайков не подаётся в token readout как содержимое. Значит, продолжение dwell исправило наличие момента для commit, но не превратило насыщенный raster в полезный код содержания.

## Event Ledger: план интеграции после исправления кодирования

Добавить append-only запись с одним `event_id` на физический tick и явными ссылками `conversation_id`, `sequence_id`, `token_step`, `branch_id`, `input_prefix_hash` и `clock_id`. В каждой записи хранить: `tick_id`; onset/continuation; текущий token BPE id и происхождение prefix (`prompt`, `gold` только в диагностике, либо `predicted`); zonal raster и его размерность; raw activity; zone proposal/winner; final Mesh source; refractory comparator counters; chemistry snapshot; view (`dwell`, `span`, `history`) и использованные tick IDs; decoder top-k/logit margin/selected token; stop reason/EOS. Запись должна связывать каждый token commit с конкретным множеством физических событий, а не только с последним returned dwell. Branch snapshot/restore должен переносить runtime state и ledger cursor атомарно; исследовательский ledger не должен менять logits или physiology.

До включения такого ledger в live production его нужно проверить replay-тестом: одна и та же branch + event IDs + snapshot дают идентичный токен; восстановление другой branch не переносит cursor/chemistry; каждый committed token ссылается на свежий selected source; все тики продолжаемого dwell имеют один token_step и только первый имеет onset.

## Запуски, ограничения и целостность

| Job | Runtime/science status | RAM cap / peak | Время |
|---|---|---:|---:|
| diagnose `20263500` | PARTIAL: harness cleanup `AttributeError`; слот сохранён, повтор не выполнялся | 2.30 / 1.14 GB | 0.1 min |
| diagnose `20263501` | RUNTIME_COMPLETE / DIAGNOSTIC_COMPLETE | 2.42 / 1.19 GB | 0.4 min |
| capture `20263501` | RUNTIME_COMPLETE / COMPLETE | 2.26 / 1.16 GB | 0.5 min |
| generate-heldout `20263501` | RUNTIME_COMPLETE / COMPLETE | 2.37 / 1.16 GB | 0.6 min |
| generate-reserved `20263501` | RUNTIME_COMPLETE / COMPLETE | 2.35 / 1.15 GB | 0.5 min |

Использовано 5 из максимум 8 новых защищённых слотов. Каждый запуск был последовательным через установленный Windows limiter, CPU cap 40%, CUDA скрыта; пиковая RAM ниже выделенного cap. Seed `20263500` не проходил capture/generation, потому что единственный diagnose слот завершился harness-ошибкой и повтор запрещён. После обнаружения ошибки исправлен только lab runner: он больше не удаляет learner attribute, которым владеет cleanup `evaluation_context()`. Добавлена регрессия; тесты после repair — **7/7 PASS**. Исходные task files сохранены; prepatch source и diff включены.

Все четыре завершённых model jobs прошли independent rescore. Общий prefix physical parity между сравниваемыми free-run arms: held-out 10 пар, reserved 8 пар, `max_abs_activity=0`, source/length mismatch `0`. На каждом терминале `learning_calls=0`, checkpoint не загружался. Production pins и дополнительные observed hashes neuron/column совпали после запуска; production, checkpoint, физиология, SLL.learn и Mesh.learn не изменялись.

Полные сырые следы, rescore, job logs/ledgers, protected markers, source snapshots, input task archive и независимые offline анализы лежат в `SPEECH-021_evidence.zip`. Эта проба подтверждает восстановление времени события, но не полезной речи. Следующее решение следует принимать по селективности zonal raster и его доставке в SLL, а не по числу EOS или дополнительным recovery-тиктам.
