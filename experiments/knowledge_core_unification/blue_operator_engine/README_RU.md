# BLUE — Adaptive Hyperdimensional Operator Engine

Исследовательская библиотека для C+B+ZAP. Нативный интерфейс остаётся 64D; знания и управляющий ZAP разделены. Статус продвижения и уникальные физические прогоны — в [CYCLE_LEDGER_RU.md](CYCLE_LEDGER_RU.md).

## Как устроен кандидат

- **Чистая геометрия:** неизменяемый `KnowledgeFrame` (обычно 24D объект + 24D отношение + 16D контекст, произвольная именованная разбивка суммарно 64D). `Program`, `OperatorBank` и `PreparedResonator` создают временные координаты и полный профиль резонансов; независимый g выбирает и взвешивает страницы, не переписывает h.
- **Операторы:** TensorSketch (signed hash, event/direct/dense/FFT и явно вычисленный внешний продукт), обратимые фазовые/унитарные преобразования, переменные локальные charts. Приближённый сжатый sketch не является обратимым; дискретный фазовый оператор применим только в доказанной области, иначе явно отказывается или использует исходный float reader.
- **Планировщик:** `AdaptiveOperatorRuntime` и выбор из зарегистрированных программ под `WorkBudget`. Наблюдаемый исход записывается только после реально выполненного выбора. Веса HKB, факты, токены и нейрофизиология этим выбором не авторизуются.
- **Владение и жизненный цикл:** `PreparedModelHandle` (одно поколение банка) и `PreparedSession` (одно закреплённое h/owner/query/history). Кэшируется только невзвешенный численный вклад страницы; g и выход вычисляются заново. `HKBQueryLease` опционально связывает это с текущим фактическим HKB и его revision. Никакого скрытого re-arm, rebind или разрешения исполнения.
- **Внешняя власть:** `BoundOperatorReader` оставляет существующие factual observation, prediction, navigation и uncertainty независимыми. Новая геометрия может предложить numerical hypothesis, не записать факт.

## Интеграционный порядок

| Механизм | Статус | Что требуется до общего включения |
|---|---|---|
| Exact query-local page cache | Нативная механическая parity двух независимых owner; отдельно 12/12 при контролируемых изменениях mask; 107 archived резонансов через готовый lifecycle adapter | Opt-in; неизменяемые модель, h и известный query cadence; закрывать при мутации или откате. Stable mask reader −13,5%, changing mask лишь −1,5%; не обещать ускорение полного тика |
| Sparse/complement/direct TensorSketch | Математическая parity, static modality×width лучше measured adaptive в двух mixed streams | Использовать подтверждённый fixed backend; не смешивать bitwise и tolerance. Полная цена включает hash, scan, fold, memory, registration |
| Exact discrete canonical paths | Чистые математические программы, точная дедупликация | Не склеивать effectful history, физические тики, reward/ZAP barriers; сохранять ordered provenance и независимые receipts |
| Restricted TensorSketch unbinding | Только известный операнд + независимо подтверждённая область и rank/condition gate; real raw C сильно ограничено | При доступном h точное чтение/сохранение дешевле; inverse лишь при недоступном источнике. Residual не доказывает membership |
| Role-injective TensorSketch hashes | Сильный detached rank/Gram; fresh native two-owner не подтвердил прирост, stride сужает pair-sum coverage | Не включать default и не rehash память; проверять rank и joint support, новое поколение только после отдельной квалификации |
| Variable/growing charts | Геометрическая точность/устойчивость, удержание старого в M | Структурный FIT/CAL допуск, отказ на нарушении инвариантов; никакого обещания native expression |
| HKB query lease | Detached full factual/numerical parity, explicit revision/owner barriers | Caller-аутентифицированные generation и lifecycle; при неопределённости отказ/uncached fallback; single-writer |
| Adaptive semantic selector | Не прошёл сравнительную нативную квалификацию | Не включать по умолчанию. Новая транспортная архитектура → свежий контроль, независимый source/seed, свободный ответ и EOS |
| Spiking phase transport | Нет устойчивой нативной специфичности на текущем пути | Исследовать только после нового квалифицированного механизма передачи, не увеличивать фазовые амплитуды без причинной проверки |

Не менять main/multidimensional автоматически. Все исследования здесь отдельны от общей runtime реализации; отрицательные результаты остаются в отчётах.

## Проверка и воспроизведение

Из корня полного checkout Blue, в окружении с точным HMT14 baseline, его штатными зависимостями и CPU threads=1:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m experiments.knowledge_core_unification.blue_operator_engine.verify_cycle
```

Команда проверяет последний опубликованный SHA каждого файла по манифестам этапов, воссоздаёт логические receipts из шардов, сверяет ledger без дублирования физических тиков и запускает unittest/plain regression. Она **не** вызывает новый native simulation, не пересоздаёт обученного владельца и не утверждает, что локальная машина идентична исходной. `--skip-evidence` или `--skip-tests` разрешают частичную проверку.

Нативные fresh-run команды и точные source/seed/asset hashes указаны в отчётах:
[NATIVE_QUERY_SESSION_REPLICATION_REPORT.md](NATIVE_QUERY_SESSION_REPLICATION_REPORT.md),
[NATIVE_QUERY_CHANGING_MASK_REPORT.md](NATIVE_QUERY_CHANGING_MASK_REPORT.md),
[NATIVE_PAIRED_REPORT.md](NATIVE_PAIRED_REPORT.md),
[HKB_QUERY_LEASE_REPORT.md](HKB_QUERY_LEASE_REPORT.md).
Ранее локально сохранённые full owner checkpoints не опубликованы; их pin, размеры и hash записаны, а повторение производится на свежем owner. GPU недоступен в этом цикле на зафиксированном этапе: все заявленные физические результаты CPU.

## Рекомендуемый минимальный кандидат

Подробная карта допуска и отказов: [INTEGRATION_DECISION_RU.md](INTEGRATION_DECISION_RU.md).

Сначала библиотека чистой геометрии + точный проверяемый reader под ограниченным бюджетом. Следом query-local кеш лишь в доказанном режиме с опциональной HKB authority оболочкой. Это улучшает вычисление без изменения знания. Нативную семантику и физический отклик развивать отдельно: разделение C+B+ZAP полезно для структуры, но текущая точность чтения и последовательности не следует автоматически из высокого качества detached геометрии.
