# BLUE — generation-pinned exact PreparedSession: не перемножать неизменный h при изменении ZAP

## Контракт

PreparedResonator уже разделяет geometric DAG между выбранными страницами в **одном** read, но на следующем read вычисляет все selected page features и memory MAC заново. Предлагаемая PreparedSession хранит только **точный невзвешенный** вектор ответа каждой страницы f_i(h,operators) @ M_i (при неизменных параметрах) и опциональные промежуточные DAG nodes. При другом g_i результат (невзвешенный вектор)·g_i математически и по значениям тот же, что Prepare read. Не делим ранее взвешенный результат на g, не кэшируем argmax, decoder scores или physical output. На cache hit не пересобираем source fields и не вычисляем f_i/@M_i; сохраняется обязательное новое умножение на g_i. На miss вычислим только действительно выбранную страницу и отсутствующие зависимости, разделяя временные DAG в пределах read.

Контракт безопасности и точности:
- PreparedModelHandle регистрирует точную неизменяемую модель (OperatorBank, frozen pages/weights, программы, compiled arrays и dependency structure) и типизированный SHA-256 content digest; model generation serial strictly increases on revise, даже если веса по значению совпали. Source PreparedResonator сам mutable, поэтому проверяется cheap structural reference pin и compiled mapping contents в начале/конце read. Frozen arrays read-only, не хешируем заново все weights на каждый tick.
- Сессия привязана к **identity** owner и opaque physical owner-generation token, exact query bytes и KnowledgeFrame.identity (h bytes/names/widths), конкретному generation object и active handle. Определённый initial tick, затем consecutive readings по умолчанию. При owner/physical generation, query/frame, model generation/structure, повторе/rollback/неизвестном tick gap — очистка payload, отказ. При любом исключении в ходе вычисления — закрытие. Невалидный g отвергается до работы и не продвигает clock receipt.
- require_consecutive=False допускается только при явно известной одной физической generation даже между gaps, caller должен гарантировать отсутствие rollback/revision; библиотека **не может самостоятельно подтвердить** физическую authority. Opaque epoch обязателен и должен заменяться при восстановлении/смене источника. Никаких выводов о lifecycle из совпадения имени или числа tick.
- Лимит persistent numeric payload, bounded LRU nodes/pages. Кэш page only по умолчанию предпочтителен на коротких запросах. Невместившийся value не сохраняется persistent; обязательные local outputs/miss scratch отдельно. Отдельно Python metadata lower bound (без полной overhead allocator/bytes backing). На fail закрытие и очистка. 
- SessionRead — отдельный результат с фактическим ledger вычисленных/skipped MAC, reused/evaluated pages/nodes, cached payload, evictions. trace отражает действительно вычисленные/запрошенные nodes, а не утверждает, что полный DAG исполнен на cache hit. Не подделывает PreparedRead cost/trace.
- Это **detached operator resonance**. Не даёт HKB fact authority; существующий BoundOperatorReader должен продолжать проверять observed dependencies/currentness/Atlas epoch при каждом обращении. Нельзя кэшировать HKB evidence или native physics, не пропускаем native tick. Нельзя менять selector training feedback и цену работы в тесте чистой output parity; использовать frozen eval или фиксированный plan.

## Actual reconstruction & replay

Нативные bank receipts seed12149 и12157 (actual previous post-CA3 reads) пришли как complete, использованы реально записанные frame digest, prompt, stage, plan, selected pages и g. Повторно извлечены exact native SDR source addresses из того же source bank, исходные Geometry/KernelReader FIT weights повторно получены по оригинальному опубликованному ridge learning и CAL split. Сравнение reconstructed full read_selected:

- 12149:144/144 recorded native eval resonance outputs byte-equal, max0.
- 12157:242/242 byte-equal, max0.

Итого386/386 exact reconstruction. Это не прямые сохранённые bytes старой матрицы weights (их нет в receipts), а воспроизводимое обучение **по тем же observed source FIT/CAL** и точное подтверждение full resonance по всем использованным actual eval reads. Сохранены reconstructed page matrix SHA и model content digest. Новых физических ticks 0. Не переобучали на held responses и не использовали правильный ответ в выборе cache. Все model registration однократно ~252–462µs в измеренных stage/plan; это стоимость pin model generation, не каждого read.

Actual eligible bridge queries: только те записи, где tensor/hybrid plan и хотя бы одна из bridge pages3/4/5/7 selected. При смене plan/source/query, pos gap или отсутствии selected bridge закрыть sequence. 12149 — 144 accesses /76 queries, длины1:20,2:44,3:12. 12157 — 191 accesses /72 queries, длины1:5,2:15,3:52; 51 recorded read не имел selected bridge page и не включён в latency bridge. Это действительно наблюдавшиеся **логические read/token positions**; они НЕ выдаются за authoritative actual physical tick IDs. Нативное внедрение должно отдельно привязать их к реальному lifecycle.

Коэффициенты normalized bridge g фактически стабильны у этой выборки: 12149 68 adjacent accesses,9 коэффициентных изменений, max |Δg|0.0001112,0 смен masks; 12157 119 adjacent,27 изменённых coefficient vectors, max0.00011255,0 mask changes. Поэтому actual replay преимущественно доказывает полезность повторного обращения к прежним выбранным страницам, а не broad changing-zone policy. Отдельный controlled stress ниже проверяет сильно изменяющиеся masks.

Все 335 actual bridge accesses,5 повторов каждого baseline и cache policy, **byte-for-byte exact** к PreparedResonator.read(trace=False); сильный baseline уже compiled DAG с call-local sharing, не naive recompute. Тайминги mean of access medians, amortized с измеренным query setup+cleanup; model registration отдельно generation-level. Число MAC/products — точный логический ledger фактического backend, не hardware energy/instruction count.

| actual replay | access/query | prepared mean µs | page96 amortized µs | reduction | memory MAC prepared→cache | products prepared→cache |
|---|---:|---:|---:|---:|---:|---:|
|12149|144/76|102.435|79.175|22.7%|31680→16896|716800→376832|
|12157|191/72|121.399|71.684|41.0%|46080→17280|1085440→405504|

page96 hits/misses77/88 и150/90, actual persistent payload peak48/72 bytes. Python metadata lower bound peak752/1144 bytes. 96 bytes cap =4 bridge pages×3 resonance channels×float64; это конкретный текущий model budget, не универсальная magic constant. Суммарно доступны только4 страницы, поэтому default cap может вычисляться из declared pages×out_dim×dtype. При repeated-only sequences:12149 101.322→71.698µs amortized,12157 121.822→70.299µs.

Optional DAG4096 на actual коротких последовательностях хуже page-only (84.290/75.422 µs amortized), поскольку selected masks не менялись и почти все полезные cache hits покрываются unweighted page vector. Payload peak3120/3976 bytes+Python metadata2952/3352. Tiny48 на12157 чаще evicts, amort76.226µs, memory MAC19584 vs17280 page96, хуже при широкой смене masks. Не кэшировать всё подряд.

## Controlled stress: actual C h, контрфактические динамические g

Два source owners13411/13417, native_phasor_evidence.xz содержит actual lossless h bytes + source SHA, проверенные при чтении. Модель — реконструированный12157 B/hybrid, те же source-trained page matrices. Synthetic changing ZAP schedules (1–4 active pages, nonuniform weights) отмечены отдельно: не native learned gating. 24 sequences по16 calls для каждого hold length. Hold=1/4/16 — число contiguous reads с неизменным C frame. На каждом новом frame новый owner-generation/query session, запрещено reuse даже если gate похож. 1152 total controlled accesses,3 repetitions per policy; все выходы bitwise exact. No-cache session — контроль overhead самого pin contract без сохраняемого payload.

| hold | prepared µs | page96 amortized µs | DAG4096 amortized µs | tiny48 amortized µs | zero-cache amortized µs |
|---:|---:|---:|---:|---:|---:|
|1|173.027|203.374|215.328|203.868|200.036|
|4|185.154|109.734|99.375|190.085|213.923|
|16|188.420|48.619|45.847|193.957|211.568|

Hold1 отрицательный: no page hits, cache construction misses каждый read; **не включать для rapidly changing h**. Hold4 page96 −40.7%, MAC184512→72576, products4284416→1724416. DAG additional savings до99.375µs за счёт новых page masks с общими nodes, но persistent payload peak4000 bytes +metadata4344, не matched storage. Hold16 page96 −74.2%, MAC193152→18432 и products4423680→430080; DAG45.847µs при более высокой памяти. Tiny48 с broad masks thrashes (hold16 801 evictions,193.957µs) и даже проигрывает baseline.

Решение: **page-only generation-pinned cache при известной временно стабильной query/h**, cap не меньше числа возможных page response payloads, exact fallback/close при revision. DAG cache не default: оправдан лишь если активные masks действительно меняются и повторно используют дорогостоящую общую геометрию, а размер payload допустим. Rapidly changing h — plain PreparedResonator.read, не пытаться искусственно стабилизировать знание ради cache. Этот механизм снимает повторные remultiplications h, не ограничивая независимую ZAP-модуляцию.

## Native интеграционный контракт / ограничения

Кандидат готов для **отдельной** native exact parity/latency проверки на read-only held evaluation. Сессия привязана к реальному query onset, model generation и owner rollback lifecycle; caller обязан закрыть её при любом unknown physical generation, смене query/plan/frame или model update. Где фактический native call site не может подтвердить эти условия, cache недоступен. Existing PreparedResonator runtime не изменён. На selected subset исходный native KernelReader нормализует bridge_g, выполняет prepared read, затем домножает на total — оставить эту математику идентичной. Результат SessionRead.costs содержит actual сокращённую арифметику и не должен подменять старую teacher feedback стоимость в тесте чистой output parity. No-cache baseline остаётся authoritative comparison.

8/8 tests: exact changed-g outputs, missed page/available shared DAG, multi/unitary/chart generation, immutable output, LRU cap/zero cache, explicit known-gap guard, all owner/source/query/model/structure/tick stale refusals, invalid gate does not advance. Никакого изменения main/multidimensional; все результаты candidate read-only.

## Reproduction

Из среды с exact HMT14 runtime в import path, CPU1:

    python -m unittest -v experiments.knowledge_core_unification.blue_operator_engine.test_query_session
    python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_query_session --assets "$ASSETS_ROOT"

query_session_evidence.json.xz — reconstructed model/source SHA, actual sequence h/g, exact outputs, per-policy raw timings incl setup/cleanup, step costs/hits/evictions/cache bytes, controlled stress. query_session_evidence_summary.json — агрегаты, query_session_evidence_index.json — SHA/bytes/access counts. Нативные source receipts принадлежат уже существующим отдельным экспериментам; физический ledger этого пакета0.
