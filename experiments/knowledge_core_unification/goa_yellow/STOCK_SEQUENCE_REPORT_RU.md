# GOA-YELLOW: последовательность штатных RACR lease-планов

**Область:** новый detached preflight поверх уже существующих `CoordinateView`, `CoordinateLease`, `plan_role_read` и `StockRoleMatch`. Ни одного физического такта, ни одной записи в HKB/NativeKnowledgeCore, ни одного изменения Blue/RoleWindow/ASAP/пластичности. Это не scheduler и не заявка на причинный выигрыш.

## Механизм

`stock_role_sequence.py` принимает только живой одноразовый GOA readout ticket с одним полным проверенным witness. Порядок берётся из `Witness.hops` и всех их `Receipt` (сверяется exact certificate, owner/context/generation/scope version, source, subject/predicate/object), а не выводится повторно по геометрии. Два независимых подтверждения одного и того же отношения остаются двумя receipts **в одном логическом hop**; они не считаются дополнительным шагом логического вывода. Guards сохраняются в proof contract и не превращаются в физические этапы.

На каждую подтверждающую строку необходим заранее существующий owner-bound `CoordinateLease` и текущий stock `Activation`; её геометрия должна содержать ровно object/relation/context, все три literal 64D lanes. Все leases должны быть в одном native owner/bank, одном неизменяемом поколении банка и context epoch. Отдельно проверяется явная ассоциация graph owner ↔ native owner, page key/revision/event/SHA, зона, kind, tile, weight, f32 bytes. Stock `plan_role_read` вызывается на каждом шаге. Весь результат выдаётся только после повторной валидации всех native leases и текущего graph owner. Любая неполнота/deferred, duplicate, изменение порядка, неправильный role/source, stale state либо неверный proof pin отклоняет весь запрос; исходный ticket потребляется либо закрывается, частично принятый план не возвращается. Банк и HKB не копируются и не меняются.

Ограничение: max 21 штатный lease (3 × 64D lanes; max 64 lanes исходного контракта). Каждый `SequenceStep` сохраняет `(hop ordinal, receipt ordinal, FactPin, StockRoleMatch)` и полный proof pin. `StockSequence.stock_plan_calls` равен числу принятых планов; это не количество физических операций. Все `execution_permitted=False`.

## Контроли и результаты

Проверено поверх локального GY02 `658aa5e3` с фактическими stock Python-модулями и отдельным pinned HKB Ultimate Map/read (`a262b357b...`, SHA исходника `68e2cecd...`).

- **49/49** общих тестов (38 предыдущих + 11 новых). Native values здесь получены actual stock `NativeKnowledgeCore`, но события acquisition являются **synthetic fixture values**; это не положительная физиологическая квалификация.
- 2 логических hops `a→b→c`, 3 ordered source receipts (два независимых источника у первого hop), 9/9 exact stock role lanes; дополнительный guard актуален, но не доставляется. Независимый повторный вызов `plan_role_read` подтвердил все 9 byte-exact page/role/weight/zone/pin descriptors. Actual HKB Map/read подтвердил guarded law fixture отдельно; его реальная immutable source revision отказала последующему preflight с прежней HKB-версией без изменения native bank.
- Все **6/6 перестановок** трёх lease inputs проверены на одном неизменном owner: только 1/6 исходный порядок принят; 5/6 отказаны. Отдельная атака добавляет неверные lease/activation с правильно подписанными порядковыми индексами: снова ровно 1/6 принято; 5/6 отказаны по фактическому несоответствию page/role/geometry или порядку. Повторный lease, missing/extra step, guard как физический step, cap 2 при требуемых 3, missing/reordered/extra role group, deferred последний stock plan, stale native и HKB поколения, context epoch reset во время preflight, чужой owner, отсутствующий join, forged proof/source отказаны. Все неудачные попытки не оставили исполнимого или многоразового ticket. Не утверждаем одинаковую вычислительную стоимость ранних отказов.
- Граница payload: 21 corroborative source receipts одного логического факта → 21 stock lease / 63 lanes / 16 128 B точных 64D f32 geometry, в пределах max64; 22 receipts → 66 lanes, отказ бюджета до возврата плана. Не считаем 21 источника 21 логическими hops.

## Ограничения и интеграция

В текущем репозитории отсутствует квалифицированный production HKB→actual native Page identity join и готовый интерфейс для исполнения многоролевой цепочки. Новый объект лишь делает цепочку проверяемой без глобальной геометрии и без изменения Blue. Не утверждает, что последующие физические окна сохранят порядок: при следующем реальном шаге энергия, активация/доза, контекст, банк или поколение могут измениться. Receiver должен заново проверить актуальность каждого lease и фактическую последовательность собственных native events, а также не смешивать несколько источников одного hop в независимые этапы вывода. Нельзя считать fingerprint спайков/Mesh фактом собственной локальной активности; для причинной проверки необходимы реальные Event/source-owned counts, full-vocabulary response и natural EOS при точных matched-parent/dose/tick controls.

До наличия этих условий — только подготовка к объединению, без включения физического пути.
