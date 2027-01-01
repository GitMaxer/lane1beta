# PURPLE — source-neutral adaptive placement (Wave16, 2027-01-01)

**NO-GO как default.** Проверенный локальный транзакционный перенос двух геометрических страниц снижает число затронутых страниц в некоторых потоках запросов, но при учёте планирования, миграций, source updates и history нет устойчивого ускорения даже относительно точно совпадающего начального статического размещения. Strong packed-flat остаётся дешевле и быстрее. Никаких изменений runtime/default, нативной квалификации Ziwago или GPU.

## Контракт и механизм

- Миграция является отдельной явной операцией, а не изменением наблюдений. Только две существующие страницы одного разрешённого домена, 48 слотов максимум, эквивалентная суммарная геометрия, те же source root/epoch, новый M-generation. План привязан к действующим поколению, source root, epoch, двум raw/combined cap и page pins.
- Поля для нового кодирования извлекаются **только из прежнего compact M**, не из наблюдений. Owner source ledger служит независимой проверкой точности новых полей, полного покрытия источника и старых неизменённых pins. Строгий refusal при ошибке, неполной странице, устаревшем поколении или cap. Не изменяется source, не допускается неявная переупаковка.
- Контроллер видит только адреса запросов и затронутые ревизией ключи, не source facts/ответы. 128 KiB ограниченной истории, recent32, 64 запросов и 48 source-revision событий. Проверка каждые16 batches, cooldown32, horizon96, minimum score improvement5%, amortization1.25. Прогноз distinct-page touches и rank-weighted чтения + source churn, отсечение по upper bound, максимум 6 пар, 64 swap candidates на пару, 8 exact геометрических кандидатов. Candidate partitions фиксируются до проверки.
- После двух dev-версий (нет убедительной выгоды, v2 не предложила ни одной миграции) v3 зафиксирована на seed23005. В dev v3 две корректные миграции; phase1 touches123 вместо134, но read334 vs330ms +~59ms migration; после смены phase2 touches110 вместо97, read289 vs266ms +60ms. Никакого подбора по held. Все старые версии, результаты и текущая реализация открыты в этой папке.

## Независимый план проверки

Три disjoint held source worlds: 23011 mixed128, 23013 dense96, 23017 skew128. По 384 batches четырёх сегментов: локальный контекст, cross-context co-read, резкая смена горячей пары и подмножества, чередование scan и чужих контекстов. 16 настоящих source transactions на мир: 8 revision, 3 revoke, single witness, qualify spare, 3 reacquire. Сравнение пяти arms с единым фиксированным общим cap для каждого мира. `placement_static` и dynamic начинают с **точно одинакового payload, partition и M generation**, проводят те же source updates, но static не мигрирует. Context и Scale — существующие сильные compact реализации; packed-flat — точный строгий source-complete контроль. Geometry/cache/history budget ≤2 MiB одинаков для геометрических arms, flat не требует geometry cache. Порядок arms рандомизирован в каждом batch, рабочий поток независим от ответов.

| World | Dynamic touches (4 chunks) | Static touches | Dynamic: read/update/maintenance ms | Static total ms | Scale total ms | Context total ms | Flat total ms |
|---|---|---|---:|---:|---:|---:|---:|
| mixed128 | 164/175/234/336 |164/208/233/328| 3281/656/250 = 4187 |4183|4066|4057|2774|
| dense96 |253/273/319/450|253/273/319/450|6071/979/64 = 7113|7016|5719|6962|3834|
| skew128 |162/207/183/343|162/255/223/331|2408/408/121 = 2938|2867|2950|2852|2342|

Totals exclude independent whole-source audit instrumentation (equivalent checks on all arms); build is independently captured in raw files. Dynamic costs include migration/plan/history/update; static controls use same source operations. Read p95/p99 mixed18.42/27.71ms vs static20.62/30.44, dense35.38/64.78 vs33.23/67.48, skew12.60/17.47 vs12.58/17.23. Timing noisy on shared CPU; no latency promotion claimed. Dynamic improves aggregate touches mixed24 and skew76; after shift/scan segment3 worsens by8 and12. Dense correctly proposes no migration. Total charged wall-time comparable or worse than matched static and flat wins all three.

Across each arm, 9,192 exact scheduled positives +24 negatives; full audits 6,514 positive +147 negatives; 165 semantic comparisons, maximum numerical difference ≤2.947e−9. All source root/epoch/dumps and exact source-qualified reads checked across every change. Four successful migrations, 55 exact touched source fields and 78 unchanged page identities verified, old issuance stale; no hidden source write, no cap expansion. Final common wire cap respected; exact totals in SUMMARY.json. Held panels ran before adding an explicit cap pin to MigrationPlan; cap was constant throughout, and final focused test covers stale-cap refusal. Read-only preconditions are stronger, no selector change.

## Ограничения

This is detached source-qualification and synthetic worlds, not native free response, EOS or biological evidence. A bounded request-derived packing model improves local geometric traffic, but history and maintenance costs offset it in all tested overall workloads. Do not select this method from held outcomes. If reused experimentally, require longer stationary workload prospectively and stronger amortization against measured actual per-page decode latency, not merely predicted touches. Preserve sole authoritative compact M and strict source completeness.

## Отдельная проверка полного удержанного heap / RSS

Fresh process per mode, independent seed23091 mixed96, common 1 MiB source+M cap, same geometry/cache/history limits as held panels, 96 focused request batches and three actual source operations. Each arm 768/768 exact scheduled and 95 positive +2 negative final full audit. Dynamic once migrated. Reachable heap de-duplicates object graphs; includes the controller's explicitly traversed bounded deque contents and temporary tuple roots (conservative), excludes allocator/library overhead separately measured by RSS. Tracemalloc warm peak reset after cold. Instrumented timing is not used for performance promotion.

| Arm | Cold heap B | Warm heap B | Warm RSS KiB | Warm traced peak B | Warm source+M wire B |
|---|---:|---:|---:|---:|---:|
| Dynamic |2,161,787|3,149,421|55,764|7,613,472|281,812|
| Static |2,158,267|2,988,183|54,380|7,473,605|281,813|
| Scale |2,738,454|3,419,948|53,528|6,854,641|285,168|
| Context |2,638,266|3,366,034|55,296|7,851,003|281,814|
| Packed-flat |2,184,444|2,230,833|49,260|5,117,263|278,394|

Dynamic +5.4% warm heap versus matched static and +41.2% versus flat. Cold RSS includes construction peak effects: no equal actual RSS claim. Retained cache and history allocations are reported separately in raw JSON; all share equal modeled maximum cap, not identical realized use.

Final guarded focused + previous regressions: **130/130 passed** in 48.037s. Five fresh-process memory probes completed. Repro: `python -m experiments.knowledge_core_unification.purple_compact_placement_jan01.benchmark 0` (0/1/2), `...heap_probe placement` (all five modes), and `...collect`. CPU with OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1.
