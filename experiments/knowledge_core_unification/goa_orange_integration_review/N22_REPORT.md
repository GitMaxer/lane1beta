# N22 — независимый экстремальный аудит common-query star G54/G55

G54: exact `8dbe9f8ab7e6574613c390d679b6c6d9b97e2f9b`. После выделения резерва для final certificate (`b3eaa81`) проверен G55 `1994dd12` (точный full SHA и файлы — N22_SOURCE_PINS.json). Никаких native тиков, графовых поисков, обучения или изменений центральной реализации.

## Математические контроли

Независимый скалярный oracle перечисляет экстремальные вершины общей simplex query и отсутствующего incumbent, а при неизвестном rival использует точное минимальное расстояние при rival=query. Формула максимума для отсутствующего Q выводится непосредственно: при обоих известных A/B квадрат Q сокращается; при неизвестном A максимум на вершине, при неизвестном B минимум ноль, при неизвестных обоих экстремум 2. Для известных Q и отсутствующего A максимум на вершине. Это проверяет именно общий Q, а не две независимые копии.

- 256 случаев (все восемь комбинаций missing/observed × 32), включая вершины, совпадающие точки, центр simplex и веса 1e-5…1e6. Все численные upper bound консервативны и совпадают с независимым экстремумом в пределах добавленной FP64 padding (1e-8 sum(weights)); точного directed-rounding сертификата нет.
- 372 независимые weighted сравнения по строкам нескольких фасетов (1/9/24/64D фасетов, 31 кандидат, три incumbents); точные self zero только при явно той же переменной, неправильный self-index/mask/shape отказывается. Независимые отсутствующие кандидаты не превращаются в одну общую переменную.

## Actual HKB: строгий механизм early stop

Три свежих controlled fixture owners seeds 22921/22927/22931. Для проверки механизма намеренно сконструирован сильный базовый блок (веса обоих фасетов 8, остальные блоки 1), а не результат подбора метрики на held данных; обобщение на реальные задачи этим не доказано. Query имеет неизвестный фасет. G51 полный independent interval не выдаёт winner даже при 39 HKB reads. G54 полный star выдаёт winner при 39, lazy — тот же winner при 17/39 (−56.4% обращений), 3/3 owners, 11 строгих rival proof на каждого (33 block eval), 1728 bytes value arrays.

Для всех 33 rival proofs независимо вычислены maxima как по всем актуальным известным фасетам, так и с заведомо неизвестными непрочитанными ролями. Условный upper покрывает полный oracle; каждый записанный certificate покрывает условный oracle и строго отрицателен. Победитель прочитал все три роли, а 22 роли проигравших не получали доказательств. Для всех 51 actual reads сверены точные frame SHA256, five-field pins и `(scope, context, time, predicate, from_role, identity, to_role)`. Источники и журнал неизменны при чтении.

Same-value source revision изменяет query evidence, но не пару geometry proof/recipe; revoke непрочитанной проигравшей роли возвращает прежний условный результат, тогда как полный fixed отказывает `partial_scope`. Отзыв прочитанной winning role также блокирует lazy winner. Это подтверждает N21 границу: даже строгая математическая separation не является утверждением об актуальности всех источников; все execution flags False.

## G55 — независимая проверка резервов/кэша

На отдельном unweighted controlled owner seed 22937 (нужны 39/39 source reads обоим), fresh 759 block evaluations, incremental 55 (+704 точных reuse), то есть 13.8× меньше вычислений block bound, но не измеренная скорость. Все source/role/frame-поля, read order, строки, geometry proof и source refusal эквивалентны; отличие только диагностических counters/cache. Дополнительный локальный cache 324 bytes, value arrays 1728 bytes. 2051-byte cap даёт явный fresh fallback, 2052 разрешает incremental; break-even memory не утверждается.

Work cap32: без proof; cap33: обе реализации сохраняют final reserve, 39 reads/33 comparisons, одинаковый строгий winner; cap66 — fresh66, incremental55 (+11 reused). На weighted fixture при budget17 cap32 отказывает, cap33 даёт строгий final certificate. Value cap 1727 отказывает star, 1728 разрешает fresh. Никаких скрытых дополнительных source reads. После same-value source revision новый incremental call меняет query evidence, не геометрию, никакого межвызовного source reuse.

Обе реализации reference/prepared точны во всех проверках; фиксированные policies × бюджеты также совпадают. Независимый preflight rejects malformed name, Unicode >256 UTF-8 bytes, 257 chars, whitespace, NUL, None в namespace/expected anchor/identity до Query.parse/HKB read. Старый N21 aggregate alias cap остаётся закрыт.

## Reproduction

`pytest -q experiments/knowledge_core_unification/goa_orange_integration_review/test_shared_star_review.py experiments/knowledge_core_unification/goa_orange_integration_review/test_facet_role_review.py`

На оригинальном G54 первичный N22 4/4; после G55 объединённый N22 5/5 и N21 4/4, всего 9/9. Дополнительных defects не обнаружено; source qualification и native semantic authority по-прежнему отдельные gates N11–N21.
