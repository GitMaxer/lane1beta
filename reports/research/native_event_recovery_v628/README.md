# V628 — восстановление реальных событий без обучения после записи источников

**Итог:** воспроизведён физиологический сбой V627. На стрессовом seed 6273 три нейтральных физических тика восстанавливают события в 12/12 первых решений и 11/12 старых ответов (прежде 0/12), без изменения проверенных весов, source memory или обучения. Сохранение непрерывной fast ALIF adaptation при одном дополнительном окне также восстанавливает 11/12. Диагностическая подстановка реально наблюдавшихся до записи мембранных напряжений даёт 11/12, refractory-only — 0/12. Нельзя включать постоянное ожидание: на здоровом seed 6271 24 тика вызывают обратную катастрофу 0/12. Это состояние-зависимый barrier и кандидат для проверяемого recovery gate, не допуск в production.

## 1. Контракт и контроль

Два ранее объявленных контрольных seed (6271 здоровый, 6273 eventless stress), новые IUPAC B-факты из V627. До source storage 12/12 A у обоих; шесть новых B записаны hippocampus-only, 54 actual physical ticks, W точно идентична. После source storage A=12/12 и 0/12 соответственно; на 6273 все 12 ответов eventless empty. Полное исходное W hash и все результаты after-source A в V628 совпали с V627 на обоих seed; повторная stock generation также побитово совпала с исходными сохранёнными row receipts. Ни один B не обучается в V628.

До начала сравнения из одного post-storage owner фиксируются exact source inventory/payload, W проектора, W named cortex FF/FB/REC slow+fast+mask, inhibitory matrices и router. Learning disabled для core, life, language loop. После каждой idle-дозы проверяются этих weights и source pins, после каждого свободного native evaluation/teacher capture — exact owner restore. Если бы arm изменил named matrices/source, он был бы исключён как no-learning recovery; все 30 arm завершились без такой мутации. Это проверка указанных матриц и source memory, не утверждение, что вся физиология статична (она специально продвигается).

Три группы контрольных воздействий:
- штатный/native query recovery extra windows 0,1,2,4,8 с release adaptation и 1/8 с непрерывной ALIF adaptation (release disabled). Нативный полный beam, full vocabulary 50 257, без forced tokens, action routing или синтетических событий. Extra windows ограничены бюджетом и могут завершиться раньше при наличии реального event.
- 3,6,12,24,48 нулевых sensory-input **полных физических life ticks с обучением закрытым**, затем одинаковый stock query. Тики фактические, с когерентной химией/корой, память неизменна. Tick counters, actual zone spike count и состояние фиксируются.
- Обратимая research-only подстановка реальных pre-B PYR refractory, voltage (v_s,v_d,v_a) или обеих групп в post-B полноправный owner. Не сброс к придуманным значениям, не перенос старого clock, весов или памяти, не override события. После фактической свободной генерации restore всех полей и exact fingerprint. Не production recovery candidate сама по себе.

Проверки A на всех 15 условиях каждого seed; B (18 heldout) и canonical train-only physical traces (6 старых train prompts, 13 ожидаемых позиций) в четырёх заранее объявленных условиях stock/query8/idle48/membrane. Не выбирать порог/дозу по heldout. Old heldout A (12) и новый B (18) не используются для принятия решения или обучения.

## 2. Главный результат: recovery без изменения learned W

| Условие | Seed 6271 A /12 | Seed 6273 A /12 | Seed 6273 first eventful /12 | Physical A generation ticks 6273 |
|---|---:|---:|---:|---:|
| Stock (1 extra + release) | 12 | 0 | 0 | 96 |
| Query 0 extra | 12 | 0 | 0 | 60 |
| Query 2 extra | 12 | 0 | 0 | 132 |
| Query 4 extra | 12 | 0 | 0 | 204 |
| Query 8 extra | 12 | **11** | 12 | 300 |
| Query 1, no release | 12 | **11** | 12 | 159 |
| Query 8, no release | 12 | 11 | 12 | 159 |
| Idle 3 | 12 | **11** | 12 | 99 (+3) |
| Idle 6 | 12 | 11 | 12 | 135 (+6) |
| Idle 12 | 12 | 11 | 12 | 99 (+12) |
| **Idle 24** | **0** | 11 | 12 | 99 (+24) |
| Idle 48 | 12 | 10 | 12 | 96 (+48) |
| Refractory pre-B | 12 | 0 | 0 | 96 |
| Voltage pre-B | 12 | **11** | 12 | 105 |
| Voltage+refractory pre-B | 12 | **11** | 12 | 105 |

После query8 у stress 6273 67 actual extra windows на первые решения 12 запросов, все 12 реальных первых events восстановлены. При release=False достаточно 12 extra windows (по одному); query8 no-release совпадает с query1 no-release по фактическим generation ticks и поведению. При idle3 все 12 первых events без extra windows, 11/12 старых ответов, 99 generation ticks +3 physical idle. Оставшийся неправильный ответ после этих восстановлений — **eventful immediate EOS**, не eventless empty. Idle48 на stress 10/12. На здоровом seed idle24 потерял все 12 A как именно eventless empty, не EOS. Прежняя доступность восстанавливается после idle48. Ни один из четырёх проверенных B outcomes не освоен (0/18), как и ожидается без обучения. Это возврат доступа к уже приобретённому, не создание нового знания.

### Реальные канонические training traces

| Условие | 6271 eventful /13 | 6273 eventful content /7 | 6273 eventful STOP /6 | 6273 total /13 |
|---|---:|---:|---:|---:|
| Stock | 13 | 0 | 1 | 1 |
| Query8 | 13 | 7 | 6 | 13 |
| Idle48 | 13 | 7 | 6 | 13 |
| Membrane pre | 13 | 7 | 6 | 13 |

Это фиксированное подмножество 6 canonical train prompts, не 52 wide rows. В V628 idle3 подтверждён по heldout free behavior, **не** по нему выбирали teacher trace archive и отдельно не проверяли на нём 13 teacher positions. В следующем этапе нужен train-only admission. Все реально eventful feature archives имеют exact bytes/feature/label/source-W и реальные tick receipts; eventless positions сохранены без придумывания event или признака обучения.

## 3. Причинная диагностика физиологии

- Все семь source stage checkpoints (pre_B + шесть записей) в обоих seed имеют одно и то же значение hash набора named weights внутри seed. Оба заканчивают на native physical tick 149, phase awake, ATP≈0.946, p_release≈0.997. Ни общее истощение, ни сон сами по себе не объясняют различие.
- Post-source средние v_s двух колонок: здоровый [-52.53,-60.93], stress [-52.62,-52.66]. Post-source refractory fraction stress [0,0]; восстановление одного refractory не помогает. У healthy idle24, где возникает eventless, первая колонка refractory fraction 0.41 и last_spike_total 52; не монотонная функция elapsed time или среднего ATP. Это temporal observations, не изоляция конкретного причинного нейрона.
- Перенос **только** pre-B v_s/v_d/v_a в post-source owner условно достаточен, чтобы вернуть eventful retrieval/11 A у stress. Перенос только refractory не даёт ни одного события. Совместный перенос membrane/refractory даёт те же 11 A и все 13 canonical eventful traces. W/источники не меняются, native clocks остаются post-B, вмешательство строго возвращено. Это причинный срез по группе мембранных параметров, не доказательство единственной причины и не разрешение на искусственный reset.
- Native release flag вызывает rebase fast ALIF theta к theta_base на входе новой реплики (см. `release_fast_spike_adaptation`); отличие True/False при одинаковом budget 1 на том же owner значимо: 0→11 correct у stress. Это причинная проверка **флага**; знак fast offset, точная последовательность порогов и связь с v_s требуют per-tick диагностики, не делаем вывод, что rebase всегда вреден. В healthy обоих условиях 12/12.
- Другая фазовая доступность может быть вызвана реальной elapsed dynamics; не существует общего гарантированного idle времени в данном sweep. Эффект условен на двух номинированных seed, а не новый независимый набор seed.

## 4. Объём и проверка

504 heldout generations (30 A-arm evaluations ×12 + 8 B checks ×18), 4 857 actual physical generation ticks плюс 975 teacher trace capture ticks (со scout), плюс 186 физически выполненных нулевых idle ticks. Не суммировать это как непрерывное обучение: каждая ветка точного одинакового snapshot, все запросы оцениваются с restore. 8 canonical eventful archives проверены по bytes/feature/labels/source W и actual event receipts; source storage 54 ticks/seed, без B replay в V628. Все 30 staged arms подтвердили unchanged named weight hashes/source inventory/payload и exact owner rollback. При здоровом и проблемном seed манипуляции membrane возвращены к оригинальным значениям. Не делаем claim о неизменности всех физиологических variables (они являются объектом восстановления).

Первый запуск остановлен только из-за отсутствующих optional zero-window receipt fields; исправлен research adapter без weakening native validation, regression test; полные панели повторены целиком, частичные артефакты сохранены отдельно в initial_blocked и исключены из итогового расчёта. 348 selected tests + 11 subtests passed, 1 warning на exact detached main d8bce5d + research overlay, CRITICALITY source gate 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71. Native replay panels исполнены на research runtime, не перепрогнаны на изменённой criticality main. Production unchanged. Не полный native suite, не G3, GPU или measured energy. `verify_results.py` построил AGGREGATE из raw. [Источники и preregistration](RESEARCH_NOTES.md).

## 5. Следующий наиболее перспективный V629

**Target-blind event-admission перед пластичностью.** Вместо всегда-включенного idle, наблюдать фактические первые события canonical training source input на исходном owner, с exact read-only rollback (без проверки ответа или target rank для выбора). Если события уже доступны, сохранять штатную траекторию. При eventless — сравнить минимально дорогие native варианты: preserve continuous ALIF vs stock, три physical idle ticks, bounded query sensory recovery. Выбор заранее объявленного policy по event receipt и физиологическим параметрам, а не heldout правильности. Отдельно проверить canonical teacher coverage idle3/no-release, которая пока не измерена, и 52 old wide trace capture. Затем только при подтверждённых реальных events запускать строго matched four B waves на новой копии с прежним W cap; сравнить joint waterfill и U→AB curriculum, удержание A, освоение B и явный U. Новые независимые seed и свежие source sets, включая healthy/no-recovery controls; не внедрять мембранный swap как поведение и не принимать positive event за правильный ответ. Если ни одна bounded recovery policy не помогает, явное событие отказа в наблюдении и no-write, но не искусственный spike или forced EOS.
