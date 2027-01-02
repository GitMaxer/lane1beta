# GOA-Orange N1 — read-only мост к существующему role-addressed transport

Основание: `GOA-orange` @ `d80d96b04a554cd5b6eb88cd7dcd6f97493de5e1`. Активные `ziwago/*`, HKB, ZAP и декодер не изменены. Это отдельный opt-in исследовательский адаптер, не новая память, не исполнение GOA гипотезы и не утверждение о семантическом улучшении.

## Контракт

* `prepare_native_read(adapter, role_addresses, atlas_digest=...)` принимает ровно три типизированных живых `RoleAddress` в существующем порядке object/relation/context. Выбор GOA остается гипотезой; `CoordinateView.compose/validate` собирает канонический h64 из точных полей текущих NKB1 страниц. Сверяются owner/bank, ревизия, context epoch, lineage, SHA страницы, event, SHA поля, зона и SHA независимой 64D lane. Digest атласа — идентификатор предложения, не источник полномочий.
* `open_native_read` вызывает существующий `NKB2GeometryPort.open` → `role_session` → stock post-CA3 `Window.afferent`. По умолчанию `observe`, активные `C`/`CB` только явно. Не допускает `flat`/`B`, принудительную ZAP-зону, подмену source carrier, fallback, новые физические тики и вызов записи/обучения через результат. Если переданы независимые FIT-контрасты, их локальный порядок вычисляет существующий `PhaseGOA.fit/order` (не новая модель и не доказательство достоверности внешнего FIT).
* Аудит сверяет роль, точный слот времени, геометрию, активацию и отложенные роли, размер дозы, нулевую дозу, исходный/выходной afferent SHA, CA3 SHA, unique zone/tick и join с реальным frame. Доза без совпавшего активного native frame не считается подтвержденной доставкой; нулевая или численно неэффективная доза — отдельно. Full bank fingerprint (включая ZAP) сверяется по уже существующему `Session.core_before` до пользовательского чтения и после, старый session сам проверяет свой scope. Нет выдачи receipt из поврежденного/нелинейного/устаревшего запроса.
* Короткий wire (`goa.orange.native.read.v1`) хранит одну таблицу из трех RolePin и индексы на нее для всех временных экспозиций вместо повторения страниц/полей. Receipt не дает `learn_observed`, `native_utility_qualified=false`, `execution_permitted=false` неизменяемы при создании/замене. Состояние организма при эксперименте откатывает существующий `evaluation_context(strict_content=True)`, не этот адаптер.
* **Граница источников:** экспериментальный `KnowledgeBody` и native NKB1 bank — разные владельцы. Нельзя объявить внешний Atlas `Frame.pins` приобретенными native страницами или напрямую преобразовать произвольную координату в native роль. Нужен отдельный доказуемый cross-owner acquisition mapping, которого здесь нет. Корректная интеграция с native `LocalReadingSession` возможна только через живые адреса ровно той же authority. Blue/ASAP/Yellow не продублированы.

## Измерения

### Реальный маленький Flat (CPU, torch 2.8 CPU)

Существующий tiny-owner fixture HMT14 (2×32, девять токенов; не полная GPT-2 модель) + stock native_audit, независимые seeds 13023 и 13027. Две настоящие нативные учебные сессии на владельца доставили локальное событие и HKB acquire (4/4 страницы без ручной генерации Event). Далее смешанные роли (две разные страницы) и два запроса — знакомый и held-комбинация — у каждого владельца. Сравнение из точного одного и того же откатываемого parent: stock, observe bridge, исходный RACR role_session CB и GOA bridge CB. После каждого запроса точное состояние/история HKB+ZAP и native checkpoint сохранены.

| Проверка | Результат |
|---|---:|
| Владельцы / страницы | 2/2 / 4/4 |
| Независимые mixed-lease владельцы | 2/2 |
| Stock vs observe идентичный native путь: токены, finish, frames, tick count, CA3 | 4/4 |
| Исходный RACR vs GOA bridge CB идентичный native путь | 4/4 |
| Совпавшие role/source/tick/zone/geometry/dose rows | 16/16 |
| Положительные и численно различимые afferents с совпавшим native frame | 16/16 |
| HKB pair operator calls через bridge (native role port) | 0 |
| Реальные физические тики, включая acquisition и все 4 arms | 136 |
| Независимые свободные ответы | **0/4**, все `[]`, `no_mesh_event` в stock и bridge |
| Сжатый wire / несжатый dataclass JSON этих 4 receipts | 16,316 / 26,592 bytes (−38.6%) |

**Важно:** join доказывает соответствие времени/адреса доставки и существующего frame; это не доказывает появление полезных спайков или влияние на смысл. Все генерации остались eventless. Не заявлять прирост семантики, обучение GOA, полный словарь или готовность активации. Native latency в повторных запусках переворачивала знак на совместно загруженном CPU (например, bridge 373 ms vs исходный 546 ms в последнем прогоне, в предыдущем 419 vs 355 ms). Это не доказанная оптимизация скорости.

### Чистые накладные расходы (нулевые физические тики)

`CONTRACT_COST_RESULTS.json` — отдельный синтетический fixture (Event только компонентный), 8/32/128 страниц при 256D/512D, равная память C, 7 чередующихся повторов original scoped role-read и bridge. Считаются вызовы свойства `NativeKnowledgeCore.pages` и полных SHA банка, не обращения к отдельному `KnowledgeBody`. Preparation отдельно. Original: 12 page-access, 3 full-bank fingerprints; bridge: 21, 4 соответственно. Полная SHA включает сериализацию JSON текущего банка, это bottleneck. Медиана bridge 10.3–187.9 ms против 7.0–143.4 ms исходного пути (1.31–1.56×), при контролируемой одной и той же памяти страниц. Дополнительный Python allocation peak около 1.2–3.3 KB, не RSS. Это цена строгой квалификации; не заменять пины приблизительной геометрией. Доказанное компактное представление receipts не равно уменьшению HKB памяти.

### Регрессии

20 новых тестов (точные 256/512D роли, stale/foreign/altered lease, прямой drift ZAP без ревизии, отказ fallback/overdose/clock/slot/geometry, нулевые/неприсоединенные дозы, фазовая перестановка только реально существующих lane, compact wire, восстановление stock scope) + 23 существующих NKB contracts: **43/43**. Синтетические unit frames не являются нативной физикой. В отдельном существующем наборе `test_native_geometric_cognition.py` 8 остальных прошли, один импорт `nkb3_unified.causal_native` не полностью материализован в sparse checkout (цепочка исторических Yellow зависимостей); не квалифицирован здесь. Никаких изменений или обходов source guards.

## Воспроизведение

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
 experiments/knowledge_core_unification/goa_orange_native/test_role_bridge.py \
 tests/test_native_knowledge_core.py tests/test_native_knowledge_coordinates.py \
 tests/test_native_role_resonance.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_native.native_smoke
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_native.contract_cost
```

Оба JSON — воспроизводимые измерения, native source pins относятся к контролируемому tiny-fixture, без приватных checkpoint/данных. Возможный следующий шаг: на независимых owner- и source-held запросах с заранее доказанными content+EOS positive controls тестировать cross-role пластику отдельно от transport, сравнивать equal-dose wrong-source/flat controls и retention после изменения источника; пока не активировать в production readout.
