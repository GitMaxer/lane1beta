# N21 — независимая проверка G49–G52: неполные фасеты и дочитывание ролей

Исходный точный срез `8d93cec0b9a27d2e1d0f02d3e76850465db9b8fa`
(G51 report `d43b3964d6c10ec6e2186c8df5608bc10d02c2f1`). Вторая проверка
после исправления владельцем G52: SHA256 файла `role_refinement.py`
`3cc5507369f1707b8e0876b6fc6cbd795a9e003158cd77a6604b3260bcf4a9dc`.
Независимые fixtures: seeds 22901, 22903, 22907, 22909, обычные `KnowledgeBody.write/read/revoke/loads`; без нативных тиков, графового поиска, обучения, изменения runtime/HKB или переноса источников.

## Результат и границы

- G49/G52 распознают чужой namespace без HKB I/O; ошибочные scope, context, time, направление роли, uncertain и противоречивый canonical alias отказываются до чтения. Реальная неверная identity при согласованной форме инвентаря не получает кандидата: `unqualified_query`. Неправильные бюджеты (0, bool, ниже mandatory, выше inventory) также отказаны.
- 4 политики × 4 бюджета проверены на независимом актуальном HKB с каноническими и неконаническими эквивалентными запросами. Все сравнения полного dataclass результата reference/prepared точны, включая чтения, границы, доказательства, отказы и recipe. HKB journal не изменён этими чтениями; валидация также проверила текущие ревизии и revoke. G49 common-query exact alias parity подтверждена отдельно.
- `KnowledgeBody.loads` на битово равном журнале создаёт **другой owner**; диагностические результаты G49 и G52 могут быть дословно равны. Ни namespace, ни recipe SHA, ни frame SHA не являются capability одного live owner. Замена source revision 0→1 тем же содержимым сохраняет геометрию, winner и G52 recipe_sha, но меняет exact query frame SHA и pins. G49 также меняет доказательства, не геометрическую классификацию. Recipe SHA — только рецепт/план, не подтверждение текущего снимка.
- Контроль, который нельзя путать с фактической квалификацией инвентаря: у реально нечитанной роли проигрывающего кандидата отозван source pin. Lazy возвращает **точно прежний** `separated_with_unread_roles`; full fixed возвращает `partial_scope` и не выдаёт winner. Контроль revoke дочитанной роли winner: lazy `partial_scope`, без winner. Это не ложное вычисление интервала, а точная граница обещания: прочитанные роли/геометрическая separation не являются утверждением о существовании/валидности *непрочитанного* знания. Даже `separated_all_roles_read` не означает все фасеты наблюдались.
- Все результативные dataclass поля `execution_permitted=False` (включая rows); никаких native lease/receiver вызовов. Программный потребитель должен сохранять тип результата и статус, не превращать `separated_candidate` или digest в native/source authority. Для такой authority нужен отдельно живой владелец, authoritative identity, revision/source qualification и physical provenance (N11–N20), а для полной текущей factual inventory — прочитать все необходимые источники.

## Найденный реальный ресурсный дефект и исправление

G52 ограничивал только RegionSpec.packets, но canonicalized FacetRequest.packet мог иметь JSON whitespace alias до 65,536 bytes на запрос. 2 блока × 129 requests = 258 × 65,536 = 16,908,288 bytes, больше 16 MiB (16,777,216); компактный RegionSpec оставался ниже cap. Оба исходных движка разбирали все aliases и возвращали `foreign_namespace` вместо отказа по ресурсу, даже без HKB I/O. Prepared cache держал raw aliases. Это нарушение заявленного input-memory contract, не доказательство ложного source admission. Владелец G52 добавил независимые aggregate request and scope caps до parsing. Повторный независимый тест обеих реализаций на исправленном файле отказал oversized input. Дополнительная рекомендация (не блокирующая source accuracy): ограничить произвольные строки expected anchor/identity/namespace до канонического digest/name либо stock HKB name bound до recipe encoding; на этом срезе они не имеют отдельного length cap.

## Воспроизводимость

`pytest -q experiments/knowledge_core_unification/goa_orange_integration_review/test_facet_role_review.py`
на G52 original: 3 passed, известный raw alias defect воспроизведён для обоих движков (в первичном прогоне xfail). После исправления: 4 passed, без xfail. Текущий regression требует строгого отказа. N21_SOURCE_PINS.json фиксирует исходные и фактически проверенные SHA256. Нет утверждения семантического/native эффекта.
