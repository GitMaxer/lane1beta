# PURPLE Wave14 — явное восстановление при неизменных raw+combined caps, доказуемые нижние границы

## Вывод

**Дополнительный research-интерфейс к bounded local Gate, не default.** Теперь отличаем три ситуации: (1) конкретный admissible layout найден и независимо проверен issuer; (2) необходимая математическая нижняя граница существующего CompactM contract уже превышает фиксированный cap, поэтому доказуемый отказ без поиска; (3) ограниченный поиск/время/семейство кандидатов не дали layout, но **это не доказательство невозможности**. Явное расширение scope поиска возможно только в указанном caller списке стадий, никогда автоматически не увеличивает бюджет и не повторяет source mutation. Обе исходные raw+combined caps и точный Pending source token проверяются.

Fresh adversarial local/context cases: расширенная компактизация пяти соседей и target-context repair девяти страниц нашли точные layouts, сохранив все остальные old page objects. Fresh global-negative class показал, что полная min-raw перестройка может сэкономить actual bytes, но проигрывает по latency/old object locality. **Явно разрешённый same-domain bridge** устраняет именно этот случай в двух независимых мирах: 130/171ms vs 5713/2674ms global recovery, 254/256 и126/128 old pins сохранены. Bridge не смешивает semantic contexts: адрес каждого slot остаётся исходным, запрещено пересечение scope/time/predicate/role/direction domain. Default bridge=false. Strong concrete layout и packed-flat остаются существенно быстрее; никаких обещаний универсального преимущества.

## Сертифицируемая граница: что именно доказано

`certified_bounds` использует authoritative Pending root (полный descriptor count, seal и owner/epoch guard). Для каждой domain записи имеют indivisible facets f_i, допустимая ширина страницы 256 или512 и 4×facets<=width. Действительная страница не пересекает domain. Для порога t, C_t — число slots с f_i≥t. Если x страниц256 и y страниц512, необходимо

```
floor(64/t) * x + floor(128/t) * y >= C_t.
```

Минимум целочисленного `x+2y` при данной необходимой constraint вычисляется точно малым перебором y. Берём максимум по порогам и базовому `ceil(sum facets/64)` внутри каждой domain, затем сумму. Это **не решение bin packing** и не утверждение достаточности; это безопасная нижняя граница raw width units. `raw_lower = 2048×min_units + sum independently serialized key/mask/proof component lengths`, не учитывает punctuation/page headers. В частности, не используем planner-only CAP=.9 или «достаточно хорошую» condition как универсальное доказательство невозможности: fixed page envelope требует только 4×facets<=width, поэтому lower обязана оставаться верной для любого admit по этому contract. Page-count lower берётся аналогично через 512 width maximum и пороги.

Для `combined_lower`: точный `source_cost(owner,incidence,root)` (source ledger + directory + incidence) плюс обязательные M metadata: empty header, все complete slot descriptor components, minimum page seals, 72 generation/epoch bytes, 8 bytes per minimum page +128 authority pins. Numeric payload нижняя граница **0**, поскольку compression ratio неизвестен; не выдумывается минимальный размер сжатого численного содержимого. Это necessary bound только fixed sole CompactM durable accounting, не проект CPU/RSS и не произвольное другое устройство памяти.

Перед возвратом **любой** `proved_raw_infeasible`/`proved_combined_infeasible` provisional lower повторно проверяется: независимый fresh `Incidence` из actual owner, точное совпадение postings/events/sources, fresh `initial_descriptors` полного qualified source inventory совпадает с Pending records, повторные guard/epoch/seal/count checks. Никакой второй persistent authority. Corrupted incidence unit test не позволяет выдать proof. Неуспешная proof audit сама по себе не становится утверждением infeasibility.

## RecoveryPlanner

- `recover(g, delta, expected_cap, expected_raw_cap, stages=('local',), policy=...)` принимает только точный research `ChurnGate`, его текущий `Pending` и existing caps. Список стадий явно передаётся в правильном порядке. Default local **никогда** не запускает context/global. Wrong cap/token/order rejected. SourceChange frame same interface и `pending_operations` proofs; очищаются только при успешном `issue`, без source replay. Ни одна stage не меняет raw/combined cap.
- `local`: до 8 same-context candidate pages, subsets размером до6, до96 bounded trials, ≤72 slots (пятистраничный local patch теперь способен решать случаи, непосильные triple). Untouched pages остаются теми же объектами; захваченные fields exact source capture; если identical prior page существует, reuses it.
- `context`: все страницы target context, максимум256 slots. Опциональный **явно включённый** `domain_bridge=True` после context failure пробует до8 иных страниц **того же domain**, до3 bridge pages/32 trials, сортировка по occupancy/slots/key. Physical coalescence может объединять разные context в одной разрешённой page, но не удаляет/усредняет context information. `bridged_pages` и absorbed seals явно отражены. No cross-domain mixing.
- `global`: только явно выбранный wider offline search, до4096 slots (проверено до259), chunks96, bounded exact geometry frontiers. Для каждой стадии first minimum raw cost **within enumerated chunk frontiers**, затем effort variant if needed. Exact full Walsh Gram bounded geometry; no source outcomes/answer labels in layout selection. Actual combined candidate bytes вычисляются после source capture; over-cap candidates не выдаются. `issue` всё равно проверяет весь exact source inventory и старые sealed pages, независимо от candidate construction.
- Model limits: geometry-call counts local2048/context8192/global16384; stage wall-check budget4/20/90s, known-array workspace8/8/16MiB; local/context/global chunk sizes24/48/96. Deadline проверяется на geometry calls/capture boundaries, **не hard real-time SLA** (BLAS call/source verification/Python allocation могут быть дольше). Subset, slot/option/frontier/work/time exhaustion явно classified `search_exhausted`; отсутствие layout в исчерпанном bounded family = `bounded_family_exhausted`, не proof. Если caller явно разрешил следующую стадию, продолжается только она. Pending unchanged при окончательном отказе.
- RecoveryGeometry ephemeral search cache, candidate `CompactM` без raw M и без retained alternative planner cache. Source fields not cached as authority. `ChurnGate.issue` existing immutable raw-cap guard + complete source verify + actual combined cap; не новая authority. Runtime, default, shared TYPES не изменены.

## Fresh adversarial recovery graphs

Семь независимых seeds, actual synthetic HKB owner/Atlas observations, initial **deliberately fragmented but fully source-qualified sole CompactM** (одна страница/slot, exact capture, issue verified), не mock field. Red witness нового slot заранее записан, затем blue qualification — same actual source root/dump/epoch across all arms. Raw cap = точная стоимость фиксированной fragmented prior; combined cap = prior fixed geometry durable wire+8192(local)/24576(context)/32768(global), до qualification. Controls: текущий context (normal+explicit rebuild), triple bounded2/3 no-global с explicit same-policy recovery, staged recovery, strong packed-flat, concrete valid structural layout source-captured (известный физический план, **не oracle answers**). Extra bridge comparison only explicitly enabled in fresh seeds22729/22731. All successful arms check complete actual fields incl negative query, old page objects measured; terminal old M is stale/pending, no fields returned.

Cases: local hot five singleton slots×33 facets +new33 → six slots can occupy two 512 pages, small triple insufficient; context hot nine×33 +3 new → twelve slots in four 512 pages, expanded local subset<=6 insufficient; global new context has no old pages in same semantic context, but same-domain cold slots may physically share a page. Dense and mixed masks independently chosen. No held answers select stages. Shared host wall-time; per-case observed latency, small panel not p99 guarantee.

| seed / case | n | context recovery ms / old pins reused | triple recovery ms / pins | staged recovery ms / stage / pins | flat normal ms | concrete direct ms / pins |
|---|---:|---|---|---|---:|---|
|22711 local dense|128|3659 /0|1248 /0|**256 /local /123**|133|180 /123|
|22717 context mixed|256|2462 /0|3571 /0|**632 /context /247**|109|354 /247|
|22723 global mixed|128|1170 /0|422 /0|2995 /global /0|55|70 /126|
|22729 global mixed|256|2205 /0|3340 /0|5713 /global /0|65|108 /254|
|22731 global dense|128|3986 /0|1036 /0|2674 /global /44|67|81 /126|
|22737 local mixed|256|2244 /0|3076 **pending**|**380 /local /251**|69|280 /251|
|22741 context dense|128|4167 /0|1094 /0|**687 /context /119**|80|317 /119|

Normal pending before recovery separately measured (staged local16/28ms, context35/27ms, global3–6ms). Stage local selected exactly 5 prior pages, verified6 fields, preserved123/128 or251/256 cold page objects, 8 geometry checks, 63 method attempts including cheap raw family refusals. Context selected exactly9 prior pages, verify12 fields, preserve247/256 or119/128, context geometry16 checks. Prior local trial limit reached after bounded enumeration (192 method attempts); older raw status `bounded_family_exhausted` before final taxonomy hardening; final exact-code replay correctly reports `search_exhausted` and proceeds only because context was explicitly authorized. Fresh mixed local22737 triple explicit full recovery failed actual combined cap; staged and concrete same numeric layout at raw562180, combined1006246≤1012344, proving feasibility with old locality intact.

Global-only cases without bridge deliberately retain **negative** timing: all source fields recover, but wider min-raw global search can be slower than previous explicit global and discard old pins. It can reduce actual durable wire: mixed128 global406109 vs flat406339 and manual prior492817; mixed256 global797883 vs flat799041 and manual prior978772. Not a general compression superiority claim, but demonstrates distinct physical memory/latency/locality tradeoff.

Optional explicit same-domain bridge, fresh global-negative class:

| seed | global staged recovery ms / old pins | explicit bridge recovery ms / old pins | bridge actual combined | flat actual combined |
|---|---|---|---:|---:|
|22729 mixed256|5713 /0|**130 /254**|982828|799041|
|22731 dense128|2674 /44|**171 /126**|957732|869848|

Bridge trials 19 each, geometry checks2/3, source captures3 (two old+new), actual old absorbed seals2, no global stage. Strong concrete same grouping has similar numeric wire and still faster (108/81ms). Bridge preserves cold-fragmentation wire (actual combined higher than global); choose explicitly for low-latency recovery and pin locality, not automatic compression. All stages exact caps and provenance.

Seven main cases: context/staged/flat/concrete each **1291/1291** positive +7/7 negative; triple 6/7 admitted,1034/1034 positive+6/6 negative, one explicit pending with stale-read refusal; bridge 2/2 admitted386/386 positive+2/2 negative. No wrong fact, no hidden cap expansion. Maximum observed normal+recovery context4170ms, triple3616ms (incl unsuccessful), staged5719ms (global), flat133ms, concrete354ms, bridge175ms. This is measured sample maximum, not p99 or real-time bound.

Final exact-code replay (tightened proof audit/exhaustion taxonomy) same source root/epoch across 4 registered outcomes: local22737 staged, context22741 staged (local `search_exhausted`, then explicit context issued), global22729 staged (local/context `bounded_family_exhausted`, then global issued), global22729 bridge (context issued). **902/902** positive +4/4 negative, same old pins retained251/119/0/254. No hidden next stage; `RecoveryPolicy` explicit options/caps tested.

## Certified impossibility vs bounded search controls

All independent proof controls source-audited with fresh Incidence and qualified descriptors, source root and epoch pins, **zero search stages** on proof. Actual source-qualified flat comparison confirms distinction between geometric raw cap and source/durable cap.

| control | seeds | key inequality | result |
|---|---|---|---|
| Basic raw |22781/83/87|necessary raw7321 > cap3265 (new actual domains)|3/3 proved raw, flat admits all9 fields each|
| Threshold-specific raw |22841/43/47|basic6819 ≤ cap6947 < strong8867 (5 indivisible 33-facet slots)|3/3 proved raw, flat admits5/5 fields each|
| Base combined |22791/93/97|source_exact≈125583–126251 > cap16405–16507; combined lower126872–127540|3/3 proved combined, flat itself cap-refuses|
| Metadata-specific combined |22851/53/57|source_exact41169–41357 < cap41813–42001 < combined lower42458–42646|3/3 proved combined, flat actual need43044–43232 also refuses|

Threshold proof adds one necessary 256 width unit (2048B) where total facets alone cannot prove. Metadata proof requires mandatory existing M directory/generation/pins; even source ledger bytes alone below cap. Combined metadata caps are immutable during actual test, derived via independent deterministic source-storage preflight before source mutation; source-only single witness journal grows, M qualified root unchanged, epoch changes, no stale field. All 12 proof flags `full_source_inventory_audited=true`; fresh source fact reads 12/72/6/24 respectively per seed. Proof elapsed ~3.7–27.7ms on these small controls, not large-scale bound. Flat raw-infeasible controls pass because raw cap scoped to geometric envelope, not arbitrary direct flat carrier. No assertion every possible abstract codec is impossible.

Feasible independent seeds22801/03/07: explicit tiny time limit and one-geometry-check limit each returns `search_exhausted`, no false infeasibility, same pending old M stale and no cap change; explicit local retry under same raw+combined caps then admitted. Unit tests also enforce descriptor/source-incidence corruption refusal, subset trial exhaustion and default stage isolation.

## Resource probe (independent mixed256, seed22747)

Actual retained gate+single CompactM+source+existing planner heap, no raw pages/M and no second retained recovery geometry. Tracemalloc reset after base retained-heap traversal; trace peak during actual commit/normal/recovery before final heap traversal. RSS includes allocator/BLAS and baseline process; memory probes instrumented wall-time, separately reported. Every arm same raw564170 and combined1011202.

| arm | current? | pre-recovery RSS KiB | post RSS KiB | recovery trace peak bytes | retained heap bytes | instrumented total ms |
|---|---|---:|---:|---:|---:|---:|
| staged local | yes257/257 |59136|65496|7365851|6874907|1539|
| triple explicit full | pending (no fields) |59084|61796|6203795|6880097|11393|
| concrete valid | yes257/257 |59136|65448|7051895|6872663|525|

Staged does not have a general RAM advantage: slightly larger transient than concrete/triple, but successfully qualifies under same cap where triple remains pending. Model cap governs durable bytes and known numerical arrays, actual full process memory measured separately; no claim runtime fits known-array cap. Old M sole retained stale carrier on pending, not second active source. Initial pre-reset traces preserved separately, not used for final peak comparison.

## Evidence and reproduction

113/113 focused combined tests, including 9 new tests: threshold bound arithmetic and stronger real source proof, raw/combined impossibility, feasible time/check exhaustion, cap/order/descriptor pins, no implicit later stage, bridge and old pins, subset exhaustion, corrupted incidence proof refusal. `bounds_panel.py`, `strong_bounds_panel.py` are fully inspectable deterministic source controls; `benchmark.py` generates fresh actual owners; `final_replay.py` validates final taxonomy; `collect.py` consolidates raw JSON. Earlier code variants and raw measurements retained to preserve negative outcomes. Final proof audit added to infeasibility certificate path; final guard replay checks representative feasible outcomes with current code. No native organism/free EOS/GPU claimed. No main/multidimensional/runtime changes, default disabled. Next step should compare actual compressed-wire-aware maintenance and safe scheduler policy on independent real states, not promote from adversarial synthetic success alone.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest experiments.knowledge_core_unification.purple_compact_recovery_jan01.test_recovery
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_recovery_jan01.benchmark 5
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_recovery_jan01.bounds_panel
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_recovery_jan01.strong_bounds_panel
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_recovery_jan01.final_replay
```
