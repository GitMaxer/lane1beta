# PURPLE Wave13 — тяжёлый churn, строгий бюджет и ограниченная трёхстраничная компактизация

## Решение

**Выбрать bounded local admission + явный pending + отдельный cap-pinned recovery как research-интерфейс, а не включать автоматический default.** Сильное новое преимущество трёх соседей доказано на отдельном adversarial source-qualified panel: в 3/3 случаях прежний V4 и pair-only после global rebuild не могли пройти реальный combined byte cap, тогда как три локальные страницы освобождали page-envelope, сохраняли 125 холодных страниц и допускали новое знание. На обычном тяжёлом churn тройка сама по себе не увеличила число допущенных транзакций; главная польза bounded-политики — не выполнять секунды глобального перепланирования скрыто внутри нормального запроса. Восстановление отдельно остаётся дорогим. Packed-flat прошёл обе последовательности полностью и остаётся сильным контрольным вариантом.

## Механизм безопасности

- `ChurnGate` — исследовательский специализированный gate поверх ранее опубликованного единственного `CompactM`, `CompactIssued`, `OwnerGuard`, `Incidence`, `Pending`, exact source-complete `verify` и отдельного raw-layout cap guard. Shared TYPES, runtime, default не меняются. То же `ReadFrame`/`SourceChange` и provenance, независимые source epoch, directory root и numeric M generation.
- `ChurnPolicy` bounded2/3 по умолчанию **не разрешает automatic global repack**. Обычная попытка использует exact full Walsh Gram, прежнюю геометрию, затем максимум 8 same-context candidate pages, до 8 пар и (для bounded3) 8 троек. Сортировка детерминирована по числу slots/facets/seals, никакие ответы не влияют на selection. Максимум 512 локальных geometry-check вызовов и 48 slots в локальной работе (fixed+new), включая captured source fields; отдельные точные Gram/beam/cache caps наследуются из ScalePolicy. Реальное wall time не является гарантированным hard deadline: source verification, Python/RSS, BLAS и общая нагрузка процесса остаются затратами. Если бюджет исчерпан, переход в **pending**, а не допуск ложного поля. `local_limit` сбрасывается в finally.
- При успешной локальной компактизации перечислены точные `absorbed_page_seals`, все остальные old untouched page objects остаются теми же. Каждое перемещённое поле заново получает exact proof через существующий issuer. Если локальный план невозможен, старый M physically retained, но retired и **никакой stale read не разрешён**.
- Явный `recover_explicit(delta,expected_cap,expected_raw_cap)` сверяет тот же pending source, epoch и оба существующих immutable caps, возвращает прежний `SourceChange` статус. Может выполнить дорогую полную перестройку **только по явному вызову**, не повторяет source mutation и не увеличивает бюджет. При невозможности остаётся pending. В основном timing harness дорогая explicit rebuild измерена отдельным low-level build/issue вызовом, public wrapper проверен самостоятельным тестом. Альтернативный wider-neighborhood поиск terminal diagnostics также явно отделён, не предлагаем автоматически запускать его при каждом pending.

## Prereg и tight budget

Fresh dense128 seed22611 и mixed256 seed22617. Для каждого заранее 18 циклов ×7 = **126 actual source transactions**: revoke-a, acquire, mask-revise, value-revise, single-witness, qualify, revoke-b. Активный inventory в конце цикла неизменен (n+duplicate); временное +1 в qualify, плотность/контексты концентрируются в меняющихся hot областях. Новые поля сохраняют cardinality отзываемых, но имеют новые masks/probabilities; source witnesses red/blue. Все источники — actual HKB owner/Atlas observations, не mock. SHA prereg `4b31e07ac56a1aeceb4cf867cf58cccea2c2cbba79fbee6aabc3f2ae48d99bdf` / `29e62c19cb3e5cba877ac9662b0d550f06572282ad0bfc3ab4e49c948edac341`; источник flat preflight применяет именно эти immutable packets до проверки остальных arms. Root/epoch/dumps equality проверяются после каждой доступной транзакции, включая source commit terminal pending. Нет held answers в выборе размещения или cap.

| мир | raw context initial | fixed raw cap | flat peak durable | fixed combined cap |
|---|---:|---:|---:|---:|
| dense128 | 196470 | **200566** | 1222283 | **1267699** |
| mixed256 | 127200 | **131296** | 854468 | **871551** |

Raw cap = исходный raw context layout+4096. Combined cap = полный durable-wire peak fixed flat control + первоначальная разница context/flat +8192, исключительно расходы фиксированных controls и заранее выбранный allowance. Все arms получают те же caps, никаких скрытых изменений. Flat не требует raw geometric bytes, использует strong single CompactM, не oracle. Durable model включает source ledger, directory, incidence, page pins, numeric payload; actual RAM вне этого wire cap. Peak shared process RSS (все arms + source ledgers в одном процессе) dense94136KiB/mixed91504KiB, это **не per-arm** RAM benchmark.

В каждой фазе issuer проверяет весь exact source inventory root и old sealed pins + полные изменённые fields. Независимый полный read audit на acquire, qualify и конце каждого цикла, прочие фазы — affected addresses + 16 deterministic independent old/negative keys. Никакой semantic answer/нативный EOS/GPU здесь не доказан. Каждое arm получает одну и ту же последовательность actual operations; если permanently pending под текущим поиском, прекращаем arm, не выдаём фальшивые ответы и не делаем его видимо «completed». Flat продолжает all126 как референс. Shared host, interleaved randomized arm order, wall-time измерения не обещают latency SLA.

## Основные severe-churn результаты

Все 126 фаз обеих prereg последовательностей выполнены flat reference. Геометрические modes source commit 118 dense /83 mixed, admit117/82, затем одинаково прекращены pending при невозможности structural layout под текущим bounded search, даже explicit same-policy full rebuild. Context прекращён раньше. **Это не доказательство математической невозможности при cap** — см. separate wider recovery ниже.

| мир | arm | source commit/admit | recovered pending / terminal | successful auto global | normal p99 / max ms | full incl recovery p99 / max ms | суммарный full ms |
|---|---|---:|---:|---:|---:|---:|---:|
| dense128 | context | 48/47 | 4/1 | 0 | 188/196 | 4279/4378 | 20809 |
| | V4 | 118/117 | 0/1 | 4 | 1940/2358 | 1945/2366 | 19323 |
| | bounded2 | 118/117 | 4/1 | **0** | **243/388** | 2379/2500 | 20363 |
| | bounded3 | 118/117 | 4/1 | **0** | **311/402** | 2122/2454 | 19782 |
| | flat | 126/126 | 0/0 | 0 | 190/264 | 209/274 | 11349 |
| mixed256 | context | 41/40 | 7/1 | 0 | 162/177 | 1960/2373 | 12174 |
| | V4 | 83/82 | 0/1 | 2 | 4155/5058 | 5233/6002 | 24488 |
| | bounded2 | 83/82 | 2/1 | **0** | **230/283** | 4100/4991 | 21726 |
| | bounded3 | 83/82 | 2/1 | **0** | **212/270** | 4080/4759 | 21117 |
| | flat | 126/126 | 0/0 | 0 | 208/259 | 221/271 | 9747 |

`normal` = normal build+issue (включает решение pending или hidden V4 global fallback); `full` = actual source commit + normal + explicit same-cap rebuild (успешная или неуспешная). Different prefixes у context/flat, не сравнивать суммы без этого условия. На matched V4/bounded prefixes normal p99 падает на ~84–95% прежде всего за счёт **отделения** дорогостоящего rebuild от normal call, не исчезновения вычисления. Explicit recovery dense bounded2/3 суммарно8665/8221ms, mixed12481/11939ms. Dense full p99 bounded3 даже выше V4 (2122 vs1945); mixed full p99 ниже, однако timing на shared host, не универсальная гарантия эффективности. Strong flat полный126/126 и меньшая суммарная стоимость.

Примеры:
- dense cycle06 qualify: V4 auto repack1826ms, bounded2 pending7.4ms + explicit1891ms, bounded3 pending8.1ms +1818ms.
- mixed cycle05 qualify: V4 auto3957ms, bounded2 pending21.7ms+3876ms, bounded3 pending40.5ms+3881ms. Следующий mixed cycle07: V4 auto5058ms, bounded2 pending19.8ms+4961ms, bounded3 pending11.4ms+4742ms.
- dense terminal transaction118 normal bounded3 24.3ms + failed recovery490.7ms; mixed terminal83 normal90.0ms + failed recovery3316.2ms. Pending source already legally committed, all retired M tickets stale, no false facts. Context terminal48/41 `budget: no conditioned allocation`; scale terminal118/83 `structural layout budget`, not combined cap. Raw max dense200543/200566, mixed131296/131296. Combined max scale1232684/1267699 and817012/871551 (below cap). No cap expansion.

Verification in all admitted common V4/2/3 prefixes: dense7222/7222 positive+2060/2060 negative, mixed9441/9441 positive+1371/1371 negative; sum **16663/16663** qualified fields and **3431/3431** negatives per mode. Full flat reference22858 positives+4420 negatives; context partial7272+1469. Geometry modes each **201 actual source transactions**, 199 admissions (dense118: 34 acquisitions/source qualifications incl final pending, 34 revisions, 33 revokes,17 source-only witnesses; mixed83:24 acquisitions,24 revisions,23 revokes,12 source-only). These are actual source commits, not all physically issued M when pending. Across source-only witness17/12 cases, M generation/qualified directory root unchanged, epoch strictly advanced, old issuance refused.

Local unchanged pins: dense8675/8682 retained, exact 7 absorbed old page seals; mixed2227/2245 retained, exact18 absorbed. ALL other unchanged pages physically identical, every affected field source-verified. Per-mode source captures dense683/mixed1050 including explicit/global rebuilds. In local success max7/13 source captures; bounded2 max local geometry checks32/37, bounded3 80/37 (limit512 not reached in main; enforced in focused test). Triple did not improve main admitted prefix; extra trial work can hurt tail. Separate adversarial panel targets genuine three-page need rather than claiming triple universally better.

## Three-neighbor advantage: independent adversarial source-qualified panel

Seeds22681/22683/22687; 128 genuine source slots, 3 hot singleton pages ×25 facets, remaining125 cold singleton pages. Manually construct deliberately fragmented **but exact source-qualified** sole CompactM using CompactPage.capture and existing issuer (no fake/omitted facts, no second M); new hot source already has one witness, second qualifies a 25-facet slot. One page cannot absorb new metadata with zero raw slack; 2 pages+new have 75 facets and cannot free a page under same raw budget; 3+new have 100 facets, can use bounded 512/split geometry and release an envelope. Pair candidates enabled and attempted (not disabled). Same raw+combined caps for all 3 arms. Cold pages cannot be absorbed because different contexts. Global search is exact-source but chooses a layout whose actual compact durable bytes can exceed cap even when raw structural bytes fit. This differentiates the two hard budgets.

| seed | fixed raw cap | fixed combined cap | V4 / bounded2 full rebuild required durable | bounded3 admitted durable | bounded3 initial normal ms | old untouched cold pages |
|---|---:|---:|---:|---:|---:|---:|
|22681|281687|326583|336063 (refused)|320004|152.24|125/125|
|22683|281563|326691|336574 (refused)|320118|206.00|125/125|
|22687|281518|324850|336150 (refused)|318253|184.25|125/125|

**3/3 terminal pending V4**, including explicit same-cap retry; **3/3 terminal pending bounded2**, initial normal pending15–24ms before failed explicit rebuild; **3/3 current bounded3**, each exact129/129 fields, no global fallback, exactly3 hot pages explicitly absorbed, **125/125** old cold pins preserved. Candidate source captures4 and full verified4; independent complete field audit129. Final repeat instrumented exact durable-wire needs (table values) and confirmed same outcome; normal decision126/126/90ms respectively, local 10 geometry checks each, 7 absorb trials (3 singles/3 pairs/1 triple; cumulative pair counter includes triple), no expansion. Original timing raw `triple_results_v1.json`; instrumented same-seed replay `triple_results.json`. A genuine conditional advantage for safe availability under actual cap, not only speed.

## Terminal diagnostic: alternative explicit bounded search, same caps

Full terminal source state re-created using preregistered source sequence and root/epoch equality, final bounded3 code. Conservative necessary raw lower bound (32 bytes/facet + independently serialized key/mask/proof components, omits page envelope and condition overhead): dense161920 <200566, mixed104594 <131296. Thus no mathematical impossibility proof.

One explicitly allowed **wider-neighborhood recovery** (48-slot chunks, candidate max24, known-array work cap8MiB, reserve0; no new authority; ephemeral search geometry discarded) under exact same source, raw+combined cap:

| terminal world | pending phase | recovered raw / cap | recovered combined / cap | elapsed incl full source audit | subsequent source sequence |
|---|---:|---:|---:|---:|---|
| dense128 |117 (transaction118)|198800/200566|1237860/1267699|3113ms|8/8 remaining admitted → full126|
| mixed256 |82 (transaction83)|129332/131296|819102/871551|6667ms|9 admitted, next terminal at transaction93|

Recovered survey dense130/130 positive +36/36 negative, mixed258/258+36/36; exact source roots/epochs match prereg. Continued transactions use ordinary bounded3, no silent alternative search. Mixed later terminal remained pending; experimental protocol allowed one alternative attempt only, so no assertion of fundamental impossibility or guaranteed full recovery. More costly wider plan is **not** a normal fallback to turn on; it should be an explicit, budget-bounded offline maintenance decision. Current public `recover_explicit` performs same-policy rebuild only; this alternative is a research diagnostic via explicitly supplied candidate issued with the same cap, not hidden in the API.

## Tests / reproducibility

104/104 focused combined tests, six new churn tests: pending/no-global then same-cap rebuild, public recovery cap pin mismatch/refusal, triple actual source with untouched old pins, strict local geometry-check limit pending then explicit recovery, source-only epoch growth without geometry work, deterministic preregistration. The final code additionally counts fixed slots in local-work cap (all observed normal captures <=13, so actual main panels satisfy this tightened bound). Timed main raw used earlier equivalent instrumentation without the extra candidate durable measurement; side replay records exact needs separately. No default, native runtime, GPU or real free response/EOS change.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest experiments.knowledge_core_unification.purple_compact_churn_jan01.test_churn
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_churn_jan01.benchmark 0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_churn_jan01.benchmark 1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_churn_jan01.triple_panel
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_churn_jan01.terminal_recovery 22617
```

Raw source-phase manifests, timings, cap and old pin counts kept in JSON; `collect.py` regenerates summary. Continue next with actual compressed/wire-aware maintenance planning and controlled stress of reserve/locality, rather than confusing raw cap feasibility, source ledger growth and live answer confidence.
