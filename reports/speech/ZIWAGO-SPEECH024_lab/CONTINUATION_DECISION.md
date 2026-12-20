# SPEECH-024 continuation — решение

**Статус:** `ALL_EIGHT_GENERATION_SLOTS_COMPLETE / FREE_GENERATION_NOT_USEFUL`
**Дата:** 2026-12-09

## Исполнение и целостность

- Архив continuation: SHA-256 `707aa51c4f6fb14a50bfead52edf61156250fe78ab6fee0719125c136af13a5a`; CRC проверен. Десять новых payload-файлов проверены по `RESUME_MANIFEST.json` и извлечены через exclusive-create; существующие файлы лаборатории не перезаписывались.
- Первый `--verify-only` остановился до ресурса и модели: сам manifest не входил в список payload-файлов, хотя требовался контроллеру. Manifest был добавлен из ZIP только после SHA-проверки всех payload. Повторный verify-only прошёл, все восемь original generation slots были `UNUSED`, admission=true (cap 2.59 GB; доступно 6.48 GB). Шесть адресных тестов: **6/6 прошли**.
- Контроллер завершил все восемь разрешённых generation jobs последовательно. Повторных capture или fit не было; новые seed, W-обновления и физиологические режимы не вводились. Финальный verify-only показал **8/8 `COMPLETE`**.
- Все восемь независимых rescore имеют `PASS / COMPLETE`. Production pins проверены до и после запусков; checkpoint не загружался, `SLL.learn()` и `Mesh.learn()` не вызывались. Старые markers и SPEECH-024 исходные capture/fit сохранены.
- Полный словарь из шести BPE-целей оставался доступен на каждой позиции. Генератор не получал gold target, кроме эталона после выбора токена для rescore.

## Свободная генерация: Frozen против Local W

На каждой ширине и для каждого arm оценено 16 строк (8 held-out + 8 reserved, два seed). `Frozen` здесь — train-fitted ridge W, установленный в disposable runtime и замороженный. `Local W` — сохранённый `span__cold_contrast`. Все числа — свободная генерация, не teacher forcing.

| Ширина / arm | Точные строки | Первый токен верен | Свежий первый event | Ошибка/отсутствие уже в позиции 0 | Закончились EOS | EOS до 4-го целевого BPE | Не дошли до EOS | Средний 6-классовый margin первого target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2×32 / Frozen | 0/16 | 1/16 | 13/16 | 15/16 | 11/16 | 8/16 | 5/16 | -0.461 |
| 2×32 / Local W | 0/16 | 2/16 | 13/16 | 14/16 | 12/16 | 6/16 | 4/16 | -0.807 |
| 2×64 / Frozen | 0/16 | 2/16 | 15/16 | 14/16 | 14/16 | 11/16 | 2/16 | -0.414 |
| 2×64 / Local W | 0/16 | 3/16 | 15/16 | 13/16 | 12/16 | 7/16 | 4/16 | -0.668 |

**Результат:** ни один из 32 ответов на arm не совпал с целевой строкой; не было ни gained, ни lost exact cases. Local W увеличил правильные первые токены с 1/16 до 2/16 при 2×32 и с 2/16 до 3/16 при 2×64, но средний margin правильного первого токена против сильнейшего из пяти конкурентов стал хуже на обеих ширинах. Среди позиций, где первый event свежий, accuracy первого токена составила 3/28 у Frozen и 5/28 у Local W. Это небольшой локальный эффект, но он не перешёл в завершённую речь.

Первый ошибочный шаг обычно возникает **на позиции 0**, когда ещё нет сгенерированного токена, способного вызвать каскадный дрейф. На 2×32 первая ошибка/пустой выход пришлись на позицию 0 в 15/16 Frozen и 14/16 Local W траекторий; на 2×64 — в 14/16 и 13/16. Начальное событие присутствовало в 13/16 примеров при 2×32 и 15/16 при 2×64, поэтому оставшиеся отказы нельзя объяснить только отсутствием спайка. Для 2×32 было три eventless первых позиций, для 2×64 — одна; эта физическая доступность совпадала между arm.

Во многих случаях decoder выбирал неправильный класс уже на старте: EOS (`<empty>`), пунктуацию, глагол или неверный субъект. Среди редких верных субъектов следующая ошибка часто была на глаголе или пунктуации. Ранний EOS и повторные циклы встречались часто; EOS сам по себе здесь не является признаком успешного ответа. Например, Local W выдал `We write We. write write`, а Frozen на той же цели остановился на `We`; другие выходы включали `I. I. I.` и повторения `We read ...`.

### Все фактические свободные строки

Ниже приведён декодированный текст; для удобства убраны только внешние пробелы tokenizer-а, пустая строка обозначена `∅`. Точные BPE ID, logits, первые ошибки и тайминг находятся в `output/generate-*/cases.jsonl` и `rescore.json`.

| Seed | Width | Split / ID | Gold | Frozen | Local W | Первый отказ F / W |
|---:|---:|---|---|---|---|---|
| 20263600 | 2×32 | heldout:0 | I read. | ∅ | We.. | p0 EOS→I / p0 We→I |
| 20263600 | 2×32 | heldout:1 | We read. | I | I | p0 I→We / p0 I→We |
| 20263600 | 2×32 | heldout:2 | I write. | . read | read I | p0 .→I / p0 read→I |
| 20263600 | 2×32 | heldout:3 | We write. | I | I. I. I. | p0 I→We / p0 I→We |
| 20263600 | 2×32 | reserved:0 | I read. | . I read | . I | p0 .→I / p0 .→I |
| 20263600 | 2×32 | reserved:1 | We read. | ∅ | We We.. | p0 EOS→We / p1 We→read |
| 20263600 | 2×32 | reserved:2 | I write. | We. | We. | p0 We→I / p0 We→I |
| 20263600 | 2×32 | reserved:3 | We write. | ∅ | ∅ | eventless@0 / eventless@0 |
| 20263600 | 2×64 | heldout:0 | I read. | ∅ | I.. | p0 EOS→I / p1 .→read |
| 20263600 | 2×64 | heldout:1 | We read. | I. | I... | p0 I→We / p0 I→We |
| 20263600 | 2×64 | heldout:2 | I write. | . | ... | p0 .→I / p0 .→I |
| 20263600 | 2×64 | heldout:3 | We write. | We | We write We. write write | p1 EOS→write / p2 We→. |
| 20263600 | 2×64 | reserved:0 | I read. | read | ∅ | p0 read→I / p0 EOS→I |
| 20263600 | 2×64 | reserved:1 | We read. | ∅ | ∅ | p0 EOS→We / p0 EOS→We |
| 20263600 | 2×64 | reserved:2 | I write. | We. | We. write write. I | p0 We→I / p0 We→I |
| 20263600 | 2×64 | reserved:3 | We write. | . I... read | . I.... | p0 .→We / p0 .→We |
| 20263601 | 2×32 | heldout:0 | I read. | ∅ | ∅ | eventless@0 / eventless@0 |
| 20263601 | 2×32 | heldout:1 | We read. | ∅ | ∅ | p0 EOS→We / p0 EOS→We |
| 20263601 | 2×32 | heldout:2 | I write. | I We... write | I We... | p1 We→write / p1 We→write |
| 20263601 | 2×32 | heldout:3 | We write. | read write read. | write write write. | p0 read→We / p0 write→We |
| 20263601 | 2×32 | reserved:0 | I read. | We We. | We We read | p0 We→I / p0 We→I |
| 20263601 | 2×32 | reserved:1 | We read. | I | . read. | p0 I→We / p0 .→We |
| 20263601 | 2×32 | reserved:2 | I write. | read write We read We. | write | p0 read→I / p0 write→I |
| 20263601 | 2×32 | reserved:3 | We write. | ∅ | ∅ | eventless@0 / eventless@0 |
| 20263601 | 2×64 | heldout:0 | I read. | ∅ | ∅ | eventless@0 / eventless@0 |
| 20263601 | 2×64 | heldout:1 | We read. | We read We read read | We read We | p2 We→. / p2 We→. |
| 20263601 | 2×64 | heldout:2 | I write. | . | ∅ | p0 .→I / p0 EOS→I |
| 20263601 | 2×64 | heldout:3 | We write. | ∅ | ∅ | p0 EOS→We / p0 EOS→We |
| 20263601 | 2×64 | reserved:0 | I read. | . | . | p0 .→I / p0 .→I |
| 20263601 | 2×64 | reserved:1 | We read. | ∅ | ∅ | p0 EOS→We / p0 EOS→We |
| 20263601 | 2×64 | reserved:2 | I write. | We write We write write | We write We write | p0 We→I / p0 We→I |
| 20263601 | 2×64 | reserved:3 | We write. | .. We | ∅ | p0 .→We / p0 EOS→We |

## Где теряется информация

- На **одинаковом префиксе** физический контур не расходился между Frozen и Local W. Независимый rescore нашёл 36 сопоставимых prefix-steps для Frozen и 39 для Local W; во всех них `physical_length_mismatch=0`, `raster_or_source_mismatch=0`, `max_activity_error=0`, `max_feature_error=0`. Разница выбора возникала на выходном W при одинаковом входном neural feature. После первого разного токена префиксы расходились, и последующее состояние уже закономерно развивалось по разным траекториям.
- При этом W не может объяснить всё: независимый offline аудит тех же train-fitted probe сообщил для бинарного различения субъектов `input 16/28 → onset FF 12/28 → span 11/28`; для глаголов `input 32/32 → onset FF 28/32 → span 23/32`. Проба ограничена двумя возможными классами на позиции и небольшим корпусом, поэтому это локализует подозрительный участок, но не является доказательством единственной причины. Субъектная информация уже неполна на входном представлении и ещё немного слабеет по пути к SLL; глагольная различимость сильнее на входе, но теряется при преобразовании FF/span.
- В free-run SLL по-прежнему выбирает среди **всех шести BPE классов**. Неверный первый класс — не OOV: это конкуренция классов в первом decoder argmax. Для многих промптов первый неверный токен выбран при наличии свежего события. Local W изменяет иногда argmax, но не восстанавливает margin и не достигает точной строки.

## Инженерное решение

**Не переносить W-кандидат в production и не включать live plasticity/Event Ledger.** SPEECH-024 показывает, что sparse event capacity восстановлена, но projector-only обучение недостаточно для полезного free BPE. Увеличение ширины с 2×32 до 2×64 также не дало точных ответов и не устранило начальную шестиклассовую ошибку.

Следующий причинный срез должен исследовать полный шестиклассовый target rank/margin для первого субъекта на последовательности **VSA/input → FF → span → SLL logits**, сохраняя один decoder, полный словарь и одинаковые физические префиксы. Приоритет — сохранить/усилить различимость субъекта уже на входе и не потерять глагольную различимость в FF/span. Сначала это проверить read-only парными feature/logit вмешательствами; затем отдельно решать, нужен ли изменённый feature projector. Не лечить симптомы позиционной маской словаря и не повышать долю спайков искусственно. SPEECH-025 не начат.

## Evidence

- `output/resume024_index.jsonl` — статусы всех восьми generation slots.
- `output/resume024_summary_1796824860520049600.json` — полная пара Frozen/Local W и первый отказ по каждой траектории.
- `output/generate-*/cases.jsonl`, `contract.json`, `rescore.json` и `output/logs/*_ledger.json` — исходные поколения, независимая реконструкция и protected launch evidence.
- `resume024_pins.json`, `RESUME_MANIFEST.json` и исходные SPEECH-024 capture artifacts фиксируют неизменность источников и результата выбора W.
- Свободных успешных завершений целевых строк: **0/64 arm-specific outputs**. Тесты: **6/6**, final slot verification: **8/8 COMPLETE**.
