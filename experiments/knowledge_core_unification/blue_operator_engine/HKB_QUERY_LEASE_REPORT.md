# HKB × PreparedSession: opt-in контракт численного query lease

**Итог:** исследовательский адаптер отделяет повторное использование unweighted numeric intermediates от фактической HKB-авторизации. Жизненный цикл покрыт проверками на актуальном `KnowledgeBody` и точной replay-геометрии реальной нативной пары 13843/13853. Это не новый нативный эксперимент, не кеширование знания/выбора токена и не автоматическое включение в организм.

## Инженерный контракт

`hkb_query_lease.py` — отдельный адаптер поверх `BoundOperatorReader` и `PreparedModelHandle`, выключен по умолчанию. Существующий HKB, runtime и selector не изменены. `begin` или контекстный `query` выдаёт непрозрачный локальный lease token; один active lease. Пины: физический owner, caller-provided физический epoch, exact canonical query, immutable frame h, фактическое объявленное начало/фиксированная cadence, HKB owner+Atlas+epoch, pinned FIT/CAL dependency binding, численная модель/поколение и структура. g и selected-page masks могут меняться между reads. `PreparedSession` кеширует только **unweighted page feature@memory**, затем при каждом read пересчитывает вклад фактического g; DAG кеш отключён, payload cap по умолчанию 96B. Фактический `KnowledgeBody.interact` и existing dependency-current check выполняются при **каждом** обращении; Interaction, retrieval, prediction/candidates, scores, chemistry и native events не кешируются адаптером. Не меняет h/M, не выдаёт разрешения на execution.

- `close`/`invalidate` и исключения закрывают кеш. Чужой lease token, owner/physical epoch, h/query, непредвиденный промежуток, unrelated HKB revision приводят к закрытию и *точному uncached fallback*, только если текущая фактическая и численная авторизация разрешают чтение. Никакого скрытого re-arm. После fallback caller должен начать новое явно закреплённое query lease.
- `stale_dependencies`, конфликт/uncertainty, location refusal, изменённый источник evidence binding или модель generation/structure: **никакой численной гипотезы**, fresh HKB Interaction остаётся авторитетом. Новый модельный generation требует новый явно привязанный bridge/model, а не вычисление старого банка.
- Изменение Atlas во время factual/dependency/numeric read: fail closed, отбрасываются и численный результат, и потенциально уже устаревшая factual Interaction (`hkb=None`). Single-writer synchronous contract, не доказательство CAS/конкурентной транзакции. Caller обязан уведомлять об actual rollback/unknown history; адаптер сам не аутентифицирует физический epoch и не двигает часы.
- Optional `WorkBudget`: перед численной работой консервативный полный uncached quote, с верхней границей cache-hit trace counters; **никаких предположений о попадании в кеш для допуска**. После исполнения проверка фактического ledger против quote. При недостаточном бюджете factual ответ остаётся, numeric read не запускается. Не добавляет физического/энергетического допуска.
- `audit_current` выполняет отдельное полное uncached сравнение, отвергает foreign receipt, changed epoch/model, tampered g/frame/output. Это проверка numerical/factual freshness, не proof of physical provenance. Отсутствие повторного вычисления weights не означает отсутствие самостоятельной проверки факта.

`operator_runtime.AdaptiveOperatorRuntime` остаётся владельцем выбора плана, work/feedback. Этот adapter предназначен для *одного уже выбранного* `PreparedModelHandle`, не создаёт дублирующий selector. При volatile plan change или revision новый bridge+lease, закрыть старый; нельзя одновременно заводить второй PreparedSession для того же read. Базовый путь остается без изменений. Пример использования:

```python
lease = HKBQueryLease(bound_operator_reader, chosen_model_handle, enabled=True)
with lease.query(packet, h, physical_owner, physical_epoch, start_tick, stride=4) as token:
    # g и tick поставляются реальным наблюдателем, а не кешем
    value = lease.read(packet, h, g, lease=token, physical_owner=physical_owner,
                       physical_epoch=physical_epoch, tick=start_tick, budget=work_budget)
    # value.hkb: заново прочитанная factual authority; value.resolution: hypothesis only
```

Stride=4 здесь только пример известного fixed physical cadence; неизвестные промежутки закрывают lease, а не принимаются автоматически.

## Проверка и источники

Точный актуальный `KnowledgeBody` blob `cc22fffdb686f02f3648382c43d9c5b23513f975`. 3 свежих typed HKB мира seed 13931/13937/13943, 4 FIT, 4 CAL, 8 held событий, по 2 независимых внешних witness/groups; реальные public forward/reverse factual queries, `capture_pair`, `pack_field` (16 typed facets × 4 coordinates), source pins. Источники синтетические declared external observations; произвольные тестовые page weights — не обученное смысловое знание. Проверены changing h при разных hold (1,4,12 accesses), реальные изменяющиеся masks/g (шесть пар страниц, разные коэффициенты). Сильная baseline: та же factual/dependency authorization + `PreparedResonator.read(trace=False)`, с существующим безопасным epoch/journal dependency cache на обеих руках, **никакого повторного использования numerical page across reads**. Времена measured after warm-up, порядок чередуется случайно, median каждого access из трёх повторов, среднее включая lifecycle. Модельная регистрация отдельно.

Две прежние реальные CPU-геометрии 13843/13853: reconstruction exact source hash, actual archived h, normalized active bridge g, exact frozen native source-fitted page weight hashes/model pin. 72/72 post-read full native resonance matrices повторно побитово совпали с существующими доказательствами, 66 bridge reads перенесены в detached lease replay. Фактические HKB packets другой declared typed fixture, **не семантическая связь с нативным миром**. Сохраняется реальная численная геометрия; новой физики нет. Дополнительные changing-mask stress runs используют те же реальные h/weights, но управляемый синтетический g/hold.

Финальный guarded fixed-backend receipt: 1314/1314 paired numeric byte equality **и 1314/1314 полных свежих HKB wire совпадений**. Внутри 864 typed reads, 288 controlled native h/g, 66 actual native archived bridge reads, 96 additional tiny-cap and work-budget reads. Плюс 19 явных lifecycle/fault actions; ни одной записи фактов адаптером. 15 unit tests (fresh factual reads count, model/new weights rebind, source revision, revoke, wrong token/owner/h, gap, rollback, mutation mid-read, cap/eviction, budget, tamper, context finally), вместе с existing query-session и bridge 29/29 PASS. Ноль новых native ticks.

## Сильнейшая typed baseline: FIT-only backend selection

Dense фиксированный оператор может завышать пользу кеша на разреженном typed h. Поэтому отдельная, заранее изолированная calibration на четырёх FIT fields каждого seed: шесть масок, 7 чередующихся timing repeats, candidates dense/event/direct/FFT/auto/outer. После математической parity verification (max absolute response drift across backends 6,66e−16; не требуем bitwise разных reduction order) **direct выбран на всех трёх seed**, без доступа к held. Перепроверили те же три held мира с новым strongest exact fixed backend: 864/864 numeric byte equality и 864/864 full HKB wire. Это matched backend replay тех же typed worlds, **не ещё 864 независимых наблюдений**. Ниже только результаты сильнейшей выбранной baseline; прежний fixed dense receipt сохранён.

| Actual typed h, controlled masks | Hold 1 | Hold 4 | Hold 12 |
|---|---:|---:|---:|
| Paired reads на hold (3 seed) | 288 | 288 | 288 |
| Direct products uncached→lease | 33264→33264 | 33264→16632 | 33264→5544 |
| Memory MAC uncached→lease | 110592→110592 | 110592→55296 | 110592→18432 |
| Page hits | 0 | 288 | 480 |
| Isolated numeric+lifecycle mean µs | 103,12→167,92 | 100,11→96,69 | 102,26→59,33 |
| Full fresh HKB+reader+lifecycle mean µs | 414,11→476,86 | 401,00→397,91 | 401,96→350,96 |

Hold=1 явно отрицательный: около +15,2% full latency, потому что h постоянно меняется и повторного чтения кешем нет. Hold=4 почти нейтральный (−0,8% full; один из трёх seed медленнее), несмотря на двукратное уменьшение арифметики. Hold=12 положительный у всех трёх (−12,7% full, −42,0% isolated numeric). Выигрыш не следует из количества произведений автоматически.

## Реальная архивная native geometry (не физический запуск)

| Метрика, 66 фактических bridge reads | Uncached | Lease96 |
|---|---:|---:|
| Products | 307200 | 102400 (−66,7%) |
| Memory MAC | 14400 | 4800 (−66,7%) |
| Isolated numeric + lifecycle µs/read | 170,72 | 113,73 (−33,4%) |
| Fresh HKB + reader + lifecycle µs/read | 522,37 | 453,60 (−13,2%) |
| Actual page hits / misses | — | 50/25 |

Оба native source owner сохраняют parity и сократили полную detached latency (13843 558,63→460,50µs; 13853 486,11→446,70µs). Эти времена включают **новый настоящий HKB read**, а не реальный физический тик. Controlled-mask native source stress при hold1 555,82→622,82µs (хуже), hold4 543,14→487,39, hold12 534,21→393,65. 288/288 exact. Не заявляется универсальная экономия времени или энергии организма.

Payload при 96B cap — до 96B (actual bridge максимум48). Измеренная нижняя граница metadata для 4 page entries до 1344B, временные numeric local_new_payload до 3120B; это не total interpreter memory. Tiny48-cap held stress: 48/48 parity, 56 eviction, 32 hits/64 misses, products393216→262144, **full latency402,82→419,90µs хуже**, даже при снижении работы. Отдельный explicit-budget96 stress: 48/48 parity, full523,02→438,33µs, фактический budget quote был разрешён независимо от cache hits; cap0 на products отказал до любой численной работы. Полный запрет бюджета выполнился с пустым payload и свежим factual output.

## Вывод и воспроизводимость

Opt-in path целесообразен только при заведомо повторяемом source h и известном стабильном owner/model, а не при потоке новых h. Он переживает changing masks/weights при неизменной геометрии, но закрывается на любое Atlas изменение даже когда оно локально безопасно для факта; это сознательно консервативный lifecycle, а не замена existing journal-locality authorization. Реальные нативные тесты 13843/13853 квалифицировали cache при неизменной внутрезапросной mask; новый detached эксперимент расширяет инженерный coverage на changing masks/authority revision и budget refusal, **не** доказывает физический runtime при этих изменениях. Не менять main/multidimensional; включение только после review и соответствующего live owner/query/generation lifecycle.

Файлы: `hkb_query_lease.py`, `test_hkb_query_lease.py`, `benchmark_hkb_query_lease.py`, `benchmark_hkb_query_backend_matched.py`, `hkb_query_lease_evidence*.json/.xz`, backend-matched receipts. `pre_guard` — ранний timing replay до work-cap/binding hardening, не суммируется с финальным. Repro: обе benchmark-команды как модули в exact HMT14 overlay, CPU threads=1 (основному benchmark передать `--assets <verified-assets>`). GPU не использован; new physical ticks=0. Все raw receipts и итоговые таблицы имеют SHA в index.
