# PURPLE Wave12 — масштабирование точной структуры HKB и локальная двухстраничная компактизация

## Вывод и решение

**Условный research-кандидат; default не менять.** Предыдущий Wave11 structural planner имел ограничение 256 slots/domain и при 256 адресах + duplicate уже отказывался. Новый bounded neighborhood planner провёл независимые полные source-qualified циклы на 128 dense, 256 mixed и 512 sparse адресах. В dense устойчивое преимущество геометрического scale над context по read/refresh/condition; в sparse context сильнее или сопоставим, с меньшей стоимостью строительства. Packed-flat остаётся сильнейшим простым носителем по RAM/скорости; структурный эксперимент не доказывает превосходства над ним.

Важный новый механизм — **bounded local absorption/двухстраничная компактизация при исчерпании жёсткого бюджета**. На том же source workload, где предыдущая версия перестраивала все 50 страниц за 5598.7ms из-за одного нового slot, V4 использует только две явным образом отмеченные ранее квалифицированные страницы и завершает операцию за 74.6ms. Fresh 256 mixed seed22563: 52.9ms на соответствующем последнем reacquisition, ноль глобальных repacks. Сами знания в этих страницах заново проходят полный exact source proof; никакие другие pages не затрагиваются. Это не «перенос старых factual answers» и не новый источник authority.

## Архитектурный механизм

- `planner.py`: из исходных логических domain (scope, time, predicate, direction, role) выделяются детерминированные локальные окна целых контекстов, максимум 24 slots. Ни одна запись не пропадает, большой контекст можно разбить на последовательные chunks. Внутренний bounded Wave11 frontier использует полный exact Walsh Gram (integer parity spectra), исходные 256/512 геометрии, exact mask/cap/condition; значения/ответы не используются при размещении. Защита от ложной affine-only проверки сохраняется.
- Локальные фронтиры объединяются глобальным Pareto beam 256 states; сохраняется точный минимальный cost каждого локального фронтира и точный достигнутый план (никаких интерполированных координат). Suffix minimum отсекает невозможные prefix assignments. Ограниченная эвристика может отказаться там, где другой поиск найдёт план; не гарантирует глобальный optimum. Не превышает фиксированный raw structural cap. Max source inventory 4096, квалифицировано не более 514 slots; это явно не испытание 4096.
- Cache содержит только геометрию: pair spectrum 256KiB, decision memo 128KiB; reader portable Walsh factors 1664KiB (весь modelled geometry cache 2MiB, одинаковый limit с context/sticky). Full Gram modeled workspace cap 4MiB; измеренный RSS/trace отдельно. Базовый chunk/global frontier limit нельзя интерпретировать как реальный RAM cap: количество transient candidate states и Python heap отдельно измерены. No decoded field cache, no alternate M.
- V1 перенёс точный глобальный план на chunks, но использовал повторный поиск при невозможности 15% reserve -> полный budget. Mixed256 при добавлении нового slot четыре раза пересобирал весь носитель.
- V2 вычисляет достижимый minimum из готовых локальных фронтиров в одном проходе и держит 15% headroom; пробует до 8 соседних pages того же domain/context при локальной невозможности. На плотном mixed этот процентный резерв оказался чрезмерным: страницы укрупнились с 50 до 22, read >2× context. Отрицательный результат сохранён.
- V3 вместо большого относительного резерва удерживает не более двух structural singleton pages, до 15% budget. В 256 mixed вернулось около 47 страниц, read близок к context, но последняя metadata expansion превышала свободные 126B, один сосед не мог освободить страницу. На dense/sparse 128/512 V3 полные отдельные панели подтвердили отсутствие global repack, по одной явно поглощённой старой странице.
- V4: сохраняется V3 reserve, но после неуспеха singleton-neighbor пробуется максимум 8 детерминированных пар из максимум 8 same-context neighbors, сначала с минимальным числом slots. Пара может coalesce с новым slot в одну страницу, освобождая целый page-envelope. При успехе `absorbed_page_seals` перечисляет точные прежние страницы; все не затронутые pages остаются теми же объектами. При невозможности — ранее существующий явный global repack или отказ; **нет тихого повышения cap**.
- `ScaleGate` специализирует только планирование/инициализацию на существующем CompactM/CompactIssued, OwnerGuard/Incidence/Pending/source complete verify. `ScaleSession` явно принимает этот точный класс Gate, наследует неизменённые read/proposal checks. Shared TYPES не меняется. Source epoch отличен от M generation. Отдельная финальная защита `ScaleGate.issue` проверяет независимый raw layout cap на любом externally supplied CompactM до inherited source+combined wire admission; полностью правильные source fields не дают права расширить геометрию сверх cap. Gate не хранит вторую копию raw M.

## Экспериментальный протокол и границы

Все данные независимые synthetic actual HKB owners/Atlas observations (не mock), две source witness groups red/blue, source dump/root/epoch equality для каждой strategy. Маски dense 8/16/24/40/56/64; mixed 1/3/7/9/13/16; skew 1/1/2/2/3/4. На каждой панели 33 фазы: initial, 24 повторных локальных source revision в восьми удалённых областях (growth/value/shrink), 3 revokes, single witness, second witness qualification, 3 re-acquisitions. Полный independent exact-issuer audit всех адресов в каждой фазе, 12 timed interleaved batches (1/4/16), три semantic proposals с одинаковыми статусом/конкурентами/provenance/support/margin. Common absolute source+M+directory+incidence+page-pin cap вычислялся из fixed context/flat initial cost ×1.3+16384, не из adaptive outcomes. Одинаковый raw layout cap для геометрии; packed-flat не симулируется oracle и имеет свой единственный CompactM. Read caches одинакового modelled cap, source data не используются при выборе структуры.

V1 seeds 22511/22517/22523; V2 22541/22543/22547; V3 22551/22553/22557. V4 exact replay того же failure seed22553 и fresh independent seed22563. Эти итерации не скрывают отрицательные варианты; V1/V2/V3 считаются промежуточными development/validation cohorts, V4 fresh mixed — самостоятельная проверка изменённого механизма. Вся матрица 11×33 complete panels: каждый из трёх modes (context/scale/flat) **105842/105842** полных положительных полей, **847/847** negative, **30119/30119** scheduled positive, **373/373** scheduled negative, **1089/1089** semantic comparisons. Ноль ошибочно допущенных полей. Дополнительный sticky control: 33+33+8 завершённых фаз. Согласованы root/epoch с соответствующей main panel для **74/74** фаз; sticky512 отдельно остановлен watchdog240s: bootstrap153.239s, восемь завершённых фаз сохранены, нет вывода по незавершённым 25. Время wall CPU на shared cloud, параллельные arm processes; сравнения внутри interleaved panels наиболее надёжны, абсолютные времена между отдельными runs не paired.

## Результаты промежуточных версий (не выкидываем отрицательные)

| версия/мир | context read ms / refresh ms | scale read ms / refresh ms | global repacks | initial pages scale |
|---|---:|---:|---:|---:|
| V1 dense128 | 8461 / 2719 | 6487 / 2238 | 0 | 89 |
| V1 mixed256 | 5593 / 2207 | 5369 / 33786 | 4 | 50 |
| V1 sparse512 | 7378 / 2872 | 7599 / 2841 | 0 | 79 |
| V2 dense128 | 9136 / 2703 | 7158 / 2587 | 0 | 89 |
| V2 mixed256 | 8321 / 3317 | 17013 / 4492 | 0 | 22 |
| V2 sparse512 | 14707 / 6036 | 14759 / 6842 | 0 | 79 |
| V3 dense128 | 9697 / 3384 | 7136 / 2490 | 0 | 104 |
| V3 mixed256 | 7399 / 2696 | 7082 / 8429 | 1 | 47 |
| V3 sparse512 | 10146 / 3858 | 10134 / 4681 | 0 | 97 |
| V4 same-seed mixed256 | 6040 / 2291 | 5837 / 2363 | **0** | 47 |
| V4 fresh mixed256 | 6216 / 2296 | 5913 / 2275 | **0** | 47 |

Same-source failure replay V3→V4: final reacquire datum-0253 5598.68→74.63ms, source capture 414→159 суммарно по 32 транзакциям, geometry candidate builds during updates1851→49, untouched pages physically preserved 1481/1483 with **exactly two** explicit page seal changes (V3 global rebuild 1433/1483). Остальные сопоставимые root/epoch совпадают; повторное время измерялось в отдельном process, поэтому не утверждаем точный 75× benchmark speedup, но замена глобальной операции локальной доказана структурно. Fresh V4 mixed: final reacquire52.87ms, 156 source captures vs context157, 2/1483 explicitly absorbed, all remaining1481/1481 retained, 49 geometry builds/22 cache hits total. Cap fixed141312B, initial raw135038, final139270, combined 727512→764921 versus context723041→760180; raw reserve улучшает worst-case, но не делает M меньше сильного context/flat.

## Финальные репрезентативные полные панели

V3 dense/sparse и V4 fresh mixed, поскольку V4 дополняет только аварийный one-page repair, без изменения обычного плана. Отдельный final guard replay ниже проверяет окончательный код во всех трёх масштабах.

| мир | arm | cold ms | read ms | refresh ms | initial→final pages | max cond initial→worst | combined bytes initial→final |
|---|---|---:|---:|---:|---:|---:|---:|
| dense128 | context | 9980 | 9697 | 3384 | 64→68 | 31.64→31.64 | 851265→944600 |
| | scale | **3540** | **7136** | **2490** | 104→105 | **8.32→8.32** | 851721→948477 |
| | flat | 842 | 4422 | 2048 | 129→130 | 1 | 813373→904726 |
| mixed256 | context | 2506 | 6216 | 2296 | 43→47 | 12.60→12.60 | 723041→760180 |
| | scale | 4431 | **5913** | **2275** | 47→49 | 12.60→12.60 | 727512→764921 |
| | flat | 504 | 4016 | 2115 | 257→258 | 1 | 714150→750371 |
| sparse512 | context | 4710 | 10146 | 3858 | 86→89 | 2.57→2.57 | 1016899→1043225 |
| | scale | 8290 | 10134 | 4681 | 97→99 | 2.52→2.52 | 1029139→1055137 |
| | flat | 1452 | 8619 | 5036 | 513→514 | 1 | 972167→998448 |

Dense read −26.4%, refresh −26.4%, condition drastically better; actual compact wire slightly higher. Mean occupancy (4×facets/width) dense scale0.661→0.649 vs context0.830→0.805, predictable tradeoff: more pages, less interference; source captures42 vs70. Mixed occupancy0.691→0.663 vs context0.755→0.691. Sparse scale0.178→0.175 vs context0.201→0.195, no read improvement/refresh regression and higher combined bytes; **choose context for sparse**, not promote adaptive scale blindly. Prior V1 sparse79 pages had lower wire than context86 but slight read loss. No universal configuration.

Full representative scale/context/flat each 29634/29634 source fields, 231/231 negative, 8229/8229 scheduled positives, 87/87 negatives, 297/297 proposals. Scale old-page identity dense3295/3296 (one explicit absorption), mixed1481/1483 (two explicit), sparse3076/3077 (one explicit); zero global fallback. Final global frontier peaks31/26/54 states, peak local frontier8/11/6, geometry delta builds/hits22/5,49/22,15/7. Single witness unchanged M/source directory but newer source epoch; actual needed combined bytes +1068/+815/+815 versus old exact wire caps. All modes refuse under tighter cap, retain old issuance as stale/pending, retry only explicit original cap. Raw layout guard rejects separately a source-qualified over-budget candidate under generous combined cap. This is stronger than treating builder's cap as authority.

Sticky control V1 independent process at matching cap/source: dense cold4074ms, read8219 vs its own flat3449; mixed cold19268, read15459 vs its own flat3893; sparse cold153239, eight phases read16423 vs its own flat3579, watchdog timeout240s. **Do not extrapolate** 8/33 prefix to full outcome. Previous Wave11 unchunked exact structural planner cold128 4652ms, 129/129 exact fields; fresh 256/512 honestly rejected `structural domain work limit` (257/513 slots including duplicate). Now chunks admit full inventory.

## Whole memory / RSS (separate fresh processes)

Pre-final exploratory dense128/skew512 memory panels started during V1/V2 development; they quantify architectural cost, not final V4 exact memory. Final mixed256 seed22589 uses V3 absolute reserve (full policy recorded; V4 changes only failure repair), all have one CompactM and zero raw M/pages. Reachable gate+M+source+planner+decoder heap excludes globals/allocator, RSS independently measured; Python tracemalloc high water excludes some BLAS external allocations.

| regime | arm | cold trace peak bytes | warm heap bytes | warm RSS KiB | refresh trace peak bytes |
|---|---|---:|---:|---:|---:|
| dense128 pre-final | scale | 11838017 | 7421003 | 71792 | 14247034 |
| | context | 18607569 | 7251929 | 75264 | 15098127 |
| | flat | 10670000 | 5104921 | 67728 | 11344071 |
| sparse512 pre-final | scale | 14350684 | 10153672 | 85148 | 16884660 |
| | context | 15587117 | 10613928 | 87412 | 18393811 |
| | flat | 12824911 | 8961440 | 81132 | 15198184 |
| mixed256 final reserve | scale | 11045306 | 8095035 | 71796 | 13720638 |
| | context | 13343116 | 8184411 | 73328 | 14831951 |
| | flat | 9587212 | 5642004 | 67284 | 10682322 |

Scale memory may save planner peak, but source ledger dominates overall. Dense warmed heap slightly larger than context; mixed final warmed RSS ~2.1% lower and heap ~1.1% lower, not dramatic. Flat clearly smaller. Full raw memory JSON includes sparse flat and all actual measurements; no cache-only claims.

## Final code tests / reproduction

98/98 focused combined research tests, including 9 new scale tests: exact chunk coverage, Pareto beam minimum preservation, full-source fields, local object preservation/source epoch cache semantics, actual hard combined cap pending, omitted-source refusal, resource/inventory cap refusal, single-page and two-page absorption under exact unchanged structural cap, fully correct externally constructed over-raw-cap candidate refusal. The deliberately fragmented two-page test constructs a sole M using actual source-qualified CompactPage captures and existing verified issuance; no mock truth. V4 full timed panels precede the final raw-cap check hardening; final guard replay measures/additionally validates the final exact code separately, rather than silently attributing pre-guard timings to it.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest experiments.knowledge_core_unification.purple_compact_scale_jan01.test_scale
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_scale_jan01.benchmark 1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 SCALE_SEED_OVERRIDE=22553 SCALE_OUTPUT_PREFIX=replay_v4 python -m experiments.knowledge_core_unification.purple_compact_scale_jan01.benchmark 1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_scale_jan01.final_guard_replay
```

Final exact-code guard replay: 33/33 phases each at dense128, mixed256 and sparse512 (registered source roots/epochs match prior full panels). Full exact audits **29634/29634** positive, **231/231** negative; no global fallback; one/two/one source-qualified absorbed pages, fixed raw and combined caps enforced. Elapsed full replay 22.0/22.7/24.4s; source refresh totals2165/2508/2742ms with final issuance guard. This replay omits timed query batches/proposals, so is separately reported rather than pooled into previous fairness measurements.

All explicit code variants and raw JSON retained, `collect.py` regenerates summary and verifies sticky source roots/epochs against same main prefix. Native organism/real free output/EOS/GPU are **not** qualified here. No runtime/default/main/multidimensional changes. Next independent gate: pre-outcome layout selection that uses context in sparse and scale in dense, charged full planner/cache RSS and actual source pipeline; do not activate from synthetic results alone.
