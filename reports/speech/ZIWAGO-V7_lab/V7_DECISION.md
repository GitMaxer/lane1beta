# Ziwago V7 — итоговое решение

**Дата:** 2026-12-11  
**Итог:** `PARTIAL` для query-preparation; `PASS` по инженерному критерию SLL pooling.  
**Среда:** изолированный Python 3.14.6; все полные прогоны — через Windows Job Object limiter; чекпоинт не загружался.

## Решение

- Сохранить `query_preparation_mode="consistent"` как **явный opt-in**, default остаётся `native`. На трёх DEV seed получено +3 совместно верных первых пар из 48 при требуемом пороге +4; полные точные ответы снизились с 1 до 0. `angle_control` и CONFIRM по критерию отбора не запускать. Гипотеза улучшения речи не подтверждена.
- Сохранить `pool_before_projection` как opt-in для frozen inference с окном >4 физических кадров; default остаётся `False`. На настоящем SLL и ненулевом TRAIN-fitted W 17-кадровый `predict` ускорился на 20.26–22.15% в четырёх сценариях. На 24 полных запросах сумма времени SLL уменьшилась на 22.48%; full-request p95 изменился на +0.13% (меньше лимита +3%), ID и последовательность свежих событий совпали во всех 24 парах. Этот результат оправдывает доступность опции, но не её глобальное включение.
- Оставить обе функции независимыми: pooling не зависит от query mode, не добавляет голоса в logits и не меняет обучение.

## Query preparation: три DEV seed

Каждый seed сравнивает две полные ветви на тех же 16 свободно генерируемых DEV prompts. Для consistent W использованы 96 TRAIN-записей, из них 92 свежих; native ridge `λ=0.001`, шесть классов. E/T и состояние на входе пары соответствовали зафиксированному протоколу. Цели подавались только независимому пост-рескореру. Порог выбора был зафиксирован заранее: минимум +4 joint первых двух токенов из 48 и преимущество на двух seed.

| Seed | Legacy joint | Consistent joint | Pair wins: consistent / legacy / tie | Полный exact legacy / consistent | Свежий первый токен legacy / consistent |
|---:|---:|---:|---:|---:|---:|
| 20264018 | 2/16 | 4/16 | 3 / 1 / 12 | 0 / 0 | 15 / 15 |
| 20264019 | 3/16 | 2/16 | 0 / 1 / 15 | 1 / 0 | 15 / 15 |
| 20264020 | 0/16 | 2/16 | 2 / 0 / 14 | 0 / 0 | 11 / 14 |
| **Всего** | **5/48** | **8/48** | **5 / 2 / 41** | **1 / 0** | **41 / 44** |

| Совокупная метрика | Legacy | Consistent | Δ |
|---|---:|---:|---:|
| Верный первый токен | 14/48 | 16/48 | +2 |
| Верный второй токен | 12/48 | 17/48 | +5 |
| Верны оба первых токена | 5/48 | 8/48 | +3 |
| Полный ответ, включая EOS | 1/48 | 0/48 | −1 |
| Первое свежее событие | 41/48 | 44/48 | +3 |

Порог joint **не достигнут** (`+3`, требуется `+4`). Хотя две seed имеют положительный баланс win/loss, seed 20264019 ухудшился, а число полных ответов снизилось. Поэтому нет основания выбирать consistent как улучшение генерации, открывать CONFIRM или тратить бюджет на angle-control. Таблица по семействам и seed находится в [dev_aggregate_v7.json](output/dev_aggregate_v7.json); независимый рескор каждого seed сохранён рядом с исходной траекторией.

| DEV-семейство | First correct legacy → consistent | Second correct | Joint first-two | Exact incl. EOS | First fresh event |
|---|---:|---:|---:|---:|---:|
| `dev:0` (n=12) | 5 → 8 | 3 → 3 | 2 → 3 | 1 → 0 | 12 → 12 |
| `dev:1` (n=12) | 4 → 4 | 5 → 5 | 1 → 3 | 0 → 0 | 11 → 11 |
| `dev:2` (n=12) | 2 → 2 | 1 → 4 | 1 → 2 | 0 → 0 | 9 → 10 |
| `dev:3` (n=12) | 3 → 2 | 3 → 5 | 1 → 0 | 0 → 0 | 9 → 11 |

### Пример изменения ответа

Prompt: `They walk near the lake.`  
Target IDs: `[1119, 2513, 13, 50256]`.  
Legacy IDs: `[2513, 13, 50256]` (`walk.`).  
Consistent IDs: `[1119, 2513, 2513, 921, 50256]` (`They walk walk You`).

Consistent исправляет первые два ID этого примера, но продолжает неправильно и не выдаёт полного точного ответа. Этот пример — диагностика первого шага, не свидетельство полезной законченной речи.

Запросы legacy/consistent с выключенным pooling дали p50/p95 полного запроса **4585.9/5752.1 мс** и **4152.9/5657.1 мс** соответственно на 48 DEV-измерениях. Эти числа сравнивают query mode и не являются замером pooling.

## SLL pooling: kernel и полный запрос

Все опыты forward-only: без SLL.learn, Mesh.learn и checkpoint. Для полного маршрута использованы 24 реальные V6 TRAIN prompts как входы, consistent query preparation и consistent W с SHA-256 `0bcf8fc723535972bf1e44f64357741e88a26e8eb2b8f64f9da615f79874b9e4`, обученный только на V7 TRAIN capture. Цели не передавались в генератор и не использовались для оценки. Один CPU thread. Первый запуск сохранил первые четыре пары; после ошибки только в progress-print была исправлена телеметрия и выполнены оставшиеся 20 запросов. Сохранённые первые четыре пары не повторялись.

### Изолированный SLL kernel

На SHA-проверенных настоящих V6 teacher frames, с ненулевым TRAIN ridge W, выполнено по 30 чередуемых пар для каждой комбинации: окно 1/4/17 × fresh/silent × full/subset vocabulary.

| Окно | Изменение медианы `predict` | Вывод |
|---:|---:|---|
| 1 кадр | −0.73%…+0.58% | Значимого выигрыша нет |
| 4 кадра | −0.46%…+4.84% | Устойчивого выигрыша нет |
| 17 кадров | **20.26%…22.15% быстрее** | Цель ≥10% выполнена во всех четырёх сценариях |

Пример 17 кадров/full/fresh: **1.03890 → 0.82845 мс** (`pool=false → true`). Decoder-only максимум: feature error `2.98e−8`, logit error `2.98e−7`, semantic mismatch `0`, silent-stop mismatch `0`. Отдельный kernel JSON: [sll_pool_benchmark.json](output/sll_pool_benchmark.json).

### Полный путь, 24 paired prompts

| Показатель | Pool OFF | Pool ON | Изменение ON против OFF |
|---|---:|---:|---:|
| Полный запрос p50 | 3899.11 мс | 3916.66 мс | +0.45% |
| Полный запрос p95 | 4136.91 мс | 4142.14 мс | +0.13% |
| Сумма SLL `predict` | 144.3219 мс | 111.8805 мс | **−22.48%** |
| Число вызовов SLL | 84 | 84 | — |
| Различия сгенерированных ID | — | **0/24 пар** | Совпали |
| Различия последовательности свежих событий | — | **0/24 пар** | Совпали |

На новых 20 парах max feature abs error `7.45e−8`, max logit abs error `8.05e−7`; четыре ранее сохранённые пары не содержат feature/logit-diff полей, поэтому эти maxima относятся к `n=20`, тогда как полная ID/event parity относится ко всем 24. Полный p95 вырос на `0.13%`, что ниже протокольного потолка `3%`; p50 вырос на `17.55 мс`, небольшой сдвиг на этой выборке. Лимитер: RAM 13%, CPU 30%; системный пик Job Object `1.69 ГБ` при cap `2.22 ГБ`. Полные данные: [pool_full_request_on_off_retry2.json](output/pool_full_request_on_off_retry2.json), trace-файлы двух частей и логи запусков.

## Изменения кода и состояние

- [query_preparation.py](../../../ziwago/cognition/language/query_preparation.py): чистая подготовка ordered BPE-запроса, режимы `consistent` и `angle_control`.
- [flat.py](../../../ziwago/organism/flat.py), [organism_core.py](../../../ziwago/organism_core.py), [ziwago_assistant.py](../../../ziwago_assistant.py): явная передача режима через штатную точку вызова; default остаётся `native`.
- [spiking_language.py](../../../ziwago/cortex/spiking_language.py): opt-in pool-before-projection для frozen inference и окон >4 кадров; значение сериализуется, старый state сохраняет default конструктора `False`.
- Два независимо применимых диффа: [query preparation patch](deliverables/query_preparation.patch), [SLL pooling patch](deliverables/sll_pool_before_projection.patch). Patch applicability подтверждена на сохранённых pre-V7 исходниках; полный рабочий diff фиксируется этими файлами и source-hash-манифестом.
- Адресный набор: 15 тестов ранее прошли (`v7_targeted_tests_latest.log`); production sources и benchmark runner прошли `py_compile`.

## Runtime и ограничения

- Успешные query-generation пары: seed `20264018/repair4`, `20264019/001`, `20264020/001`; по 16 DEV prompts, 48 парных примеров суммарно.
- Две preflight-остановки при низкой свободной RAM не начали модель и не импортировали Torch. Harness failures сохранены отдельно. Ошибки в двух ранних full-request попытках также сохранены: первая — import path до Torch; вторая — неверный импорт имени после Torch import, но до создания организма. Полный benchmark затем завершён на неизрасходованных входах; первый сохранённый квартет обработан ровно один раз.
- Финальный полный замер прошёл через Job Object, без CUDA и checkpoint; E/T/W не менялись; evaluation rollback возвращал chemistry tick и SLL step count к значениям до запроса; 24/24 запросов дали одинаковые ID и fresh-event последовательности между pool arms.
- Текущий free-run показывает нестабильность между seed и малую долю точных ответов. Ни один результат не подтверждает, что query mode восстановил полезную речь.

## Артефакты

- Полная обновлённая база V7: `ZIWAGO-V7_evidence_complete.zip`.
- Совокупная таблица query DEV: [dev_aggregate_v7.json](output/dev_aggregate_v7.json).
- Полный pooling benchmark: [pool_full_request_on_off_retry2.json](output/pool_full_request_on_off_retry2.json).
- Изолированный SLL kernel benchmark: [sll_pool_benchmark.json](output/sll_pool_benchmark.json).
- Команды воспроизведения и защиты окружения: [V7_REPRODUCIBILITY.md](V7_REPRODUCIBILITY.md).

## Следующее решение

1. Не переводить `consistent` в default и не открывать CONFIRM: заранее заданный порог DEV не пройден, а exact-match регрессировал.
2. Оставить SLL pooling доступным явно только для frozen длинных окон; не включать при обучении и сохранить default OFF.
3. Следующий речевой эксперимент направить на удержание содержания запроса между первым и вторым словом, с отдельной проверкой полного свободного ответа. Не расширять словарь, не добавлять второй readout и не трактовать ускорение SLL как языковой выигрыш.
