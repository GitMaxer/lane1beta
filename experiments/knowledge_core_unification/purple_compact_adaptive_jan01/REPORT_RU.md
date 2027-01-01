# PURPLE P10 — калиброванный выбор вычислителя для каждой geometry page

**Изолированное исследование sole-M CompactGate P8/P9.** Не меняет
source authority, source M, runtime, shared TYPES или defaults.
Цель: применять имплицитную Walsh-геометрию там, где она действительно
выигрывает, не ухудшая условно простой sparse read и не выдавая
flat ответы из распределённой геометрической M.

## Механизм

- Единый bounded cache содержит для каждой точной structural signature
  ровно один из двух факторов: immutable плотный dual+A или portable
  affine Walsh packed Cholesky. Нет параллельных факторов для одной эпохи/
  layout, нет source values, декодированных фактов, ответов или readout
  result cache. Exact geometric solve остаётся контрольным способом,
  а прямой packed flat разрешён только при исходном sole M flat policy.
- Предиктор времени исключительно из pre-outcome layout: width, rows,
  исходный rank q, tangent rank r, slot count, facet density, modeled
  factor bytes и workspace. Condition/rank validation проводится
  независимо исходным exact geometry factor builder; предположение о
  кондиционировании не заменяет guard.
- Frozen cost model: измерение cold build/warm solve/exact SVD на
  27 dev layouts (сиды 22001 mixed36,22003 skew48,22007 dense18,
  22009 mixed24). Все dev значения прошли exact source/reference
  verification. Fit nonnegative weighted relative least squares,
  никаких held query answers или итогов held tests во входах. Перед
  запуском held фиксируются коэффициенты и forecast hyperparameters:
  horizon32 batches, interval16, prior_weight4, initial_touches2,
  conservative 4KiB budget units. Хэш model.json для v2
  121ba36fec2cd650ece76d9a3480d418ad998e83ca3c0d1520d12068a11dc098;
  все held runs проверяют его неизменность.
- Multiple-choice knapsack выбирает по layout exact, transient
  implicit или retained dense/Walsh. Модель сравнивает ожидаемую
  вычислительную экономию, cost of cold-build/migration и реальную
  modeled factor size. План не требует обязательного заполнения
  cap. При невозможности retained factor и выгодном predicted
  build+apply — неявный фактор строится/удаляется для одного decode:
  это геометрия, не flat address answer cache.
- Периодическое forecast обновление использует только список страниц,
  затребованных каждым batch, **до декодирования**. Ни correctness,
  ни latency held outcome, ни содержимое/rank ответа не обновляют
  model. Fixed comparator с тем же модельным выбором, но static prior,
  отдельно проверен. Неизменившийся structural layout под новой
  source epoch допустимо переиспользует исключительно фактор;
  source proof и current Issued перепроверяются независимо.
- Model/plan/index/counters metadata заряжены в тот же declared cache
  cap, после churn stale shapes удаляются, изменение metadata
  не может оставить factor cache за пределом cap. DP имеет рабочий
  предел, modeled NumPy workspace ограничен до начала factor solve.
  Tiny metadata budget: без retained plan/factor, allowed exact/
  transient geometry; если work cap не допускает solve, честный
  отказ. Не утверждаем hard OS RSS cap; фактический heap/RSS и
  process peak измерены отдельно.
- V2 устраняет лишнюю третью полную проверку M на batch (полные
  pre-/post-read guards **сохранены**), повторный dense factor hash
  и повторное вычисление geometry key при уже запечатанной
  object identity текущей страницы. Фактор проверяет exact pin
  перед использованием, а декодирование — residual и текущий
  factual source. Это engineering correction, не изменение
  критерия по held ответам. При structural mutation новый key.
  Вклад timing калибровался заново исключительно на прежних dev
  worlds. Held v2 seeds полностью новые. V1 сохранён с кодом,
  исходным frozen model и сырыми результатами.

## Качество dev calibration (не обещанная точность прогноза)

27 dev layouts. Leave-one-dev-world-out median / p90 relative error:
exact 56.3% /124.9%; dense build43.6% /52.8%;
dense warm7.8% /56.4%; Walsh build22.0% /37.3%;
Walsh warm23.3% /86.7%. Прогноз imperfect, особенно exact SVD для
малых страниц; поэтому настоящий held comparison обязателен.
Ни один held ответ не использован при fit или обновлении coefficients.

## V1: негативный контроль (не скрыт)

Независимые held seeds22021 mixed48,22031 skew72,22039 dense24.
10 режимов, 7 phases, 1023/1023 положительных +48/48 отрицательных
full audits, 4345/4345+170/170 scheduled, 105/105 semantic
proposal checks в каждом arm.
Adaptive2MiB полный измеренный workload 5,732ms vs fixed Walsh5,093ms
(+12.5%); adaptive256KiB10,394 vs fixed Walsh7,959 (+30.6%).
Особенно плохо было на unretained dense pages (exact SVD fallback
дороже implicit one-shot) и sparse pages (лишняя pre-read проверка).
Это отрицательный результат, не использованный как обучающие labels.
Сохранены raw results_v1.json, model_v1.json, calibration_data_v1.json,
исходные v1 code copies для проверки различий.

## V2: новые независимые held worlds и workload shift

Seeds 22041 mixed48, 22043 skew sparse72, 22047 dense24, с
исходным Context-small sole M и exact source gate. Для flat отдельный
владелец с теми же journal bytes/source root. На каждый world один
фиксированный M/source budget для всех; отдельные **равные 2MiB и
256KiB retained geometry caps**. Explicit cold/unretained baseline
exact geometric solve, fixed dense dual, fixed portable affine Walsh
без pair split, adaptive и static selector, packed-flat control.

7 фаз: initial uniform, hot shift без source mutation, source
revision hot, structural mask growth + alternating page cycle,
revoke + sequential scan, single witness без квалифицированного
нового знания + opposite-hot, qualification spare opposite-hot.
Catastrophic page cycle выбирается только из structural page order.
Каждая фаза имеет одинаковые 32 batches 1/4/16, отдельный
complete corpus audit на холодных независимых cache, чтобы validation
не грела timed path. Общие proposal routes, source proofs и ambiguity
статусы проверяются в текущих Issued. Semantic probe также
является заранее определённым запросом; model не узнаёт его исходы.

**Каждый из 10 режимов:** 1023/1023 positive и 48/48 negative
full audit, 4335/4335 positive и 180/180 negative scheduled,
105/105 semantic status/selection/proof checks. Same-M exact
reference TOL ≤1e-8; independently source-qualified flat
cross-codec numeric difference ≤2e-8 с точным ordinal/mask.
Proposal epoch/M/source root/request SHA для одного M неизменны
при смене декодера. No native Ziwago response or EOS claim.

Полный суммарный timed workload по 7 фазам, ms (bind + read +
proposal, аудит отдельный; не включает общий source mutation,
одинаковый внутри sole geometry arms):

| Режим | Mixed48 | Sparse72 | Dense24 | Total |
|---|---:|---:|---:|---:|
| Adaptive 2MiB | 1,483 | 1,107 | 2,407 | 4,997 |
| Static modeled 2MiB | 1,646 | 1,088 | 2,369 | 5,102 |
| Adaptive 256KiB | 2,011 | 1,313 | 3,752 | 7,076 |
| Static modeled 256KiB | 1,908 | 1,355 | 3,914 | 7,176 |
| Fixed dense 2MiB | 2,790 | 1,048 | 13,074 | 16,913 |
| Fixed dense 256KiB | 4,674 | 1,709 | 13,182 | 19,565 |
| Fixed Walsh 2MiB | 1,682 | 1,427 | 2,506 | 5,616 |
| Fixed Walsh 256KiB | 2,036 | 1,325 | 4,300 | 7,660 |
| Exact SVD | 3,834 | 1,428 | 8,077 | 13,338 |
| Packed flat | 902 | 1,010 | 1,385 | 3,297 |

Adaptive 2MiB ~11% лучше одного fixed Walsh across regimes и
~4.6% лучше hindsight per-regime fixed geometric sum (5,236ms)
в этой **не interleaved** панели; static model почти то же,
поэтому динамический forecast сам по себе не даёт сильного
доказанного выигрыша. Tiny 256KiB ~7.6% быстрее fixed Walsh,
в основном dense (3,752 vs4,300); V1 tiny exact fallback
устранён predicted transient implicit method (не raw/flat copy).
Packed flat ~34% быстрее adaptive 2MiB aggregate.

Catastrophic alternating mixed: adaptive2MiB260ms vs fixed
dense829ms, Walsh368ms; adaptive256KiB495 vs Walsh570ms.
Dense alternating: adaptive2MiB400 vs dense2443/Walsh432, tiny
765 vs fixed Walsh914. Sparse alternating old dense211ms vs
adaptive226, tiny adaptive319 vs Walsh276 (отрицательный).
Не обещаем победы на каждой странице или workload.

Actual assignments 2MiB: mixed 8 Walsh, sparse12 dense, dense12
Walsh; при добавлении spare соответствующий малый backend/ exact.
Tiny final counts over phases: mixed 474 retained Walsh decode,
154 transient,5 exact; dense333 retained Walsh,615 transient,5 exact;
sparse124 dense,557 Walsh,22 exact. Exact geometry fallback due
numeric/condition failure не происходил в normal held panel.
Plan switches 2MiB mixed0/sparse2/dense2; tiny24/5/24.
Plan total overhead ~5.4/12.3/11.0ms по всем 7 phases на2MiB;
metadata и factors остаются в hard cap. Strict 512KiB modeled work:
511 recovered/512 refused positive, 48 negatives, никакой wrong
выдачи. Размер persistent budget не выдаётся за OS RSS limit.

## Supplemental heterogeneous held world

Seed22049,48 identities; alternating contexts sparse/mixed/dense
(до 64 facets), один M действительно содержит разные density layouts.
Frozen v2 без rerun calibration: 2MiB adaptive **9 Walsh +3 dense**
исходно, в отличие от all-Walsh fixed. После revoke 8 Walsh+3 dense.
При tiny cap часть страниц transient, не flat.

7-phase sum: adaptive2MiB1579ms, static1477ms, fixed Walsh1558ms,
dense4096ms, flat1007ms. Tiny dynamic1799ms, static1814ms,
fixed Walsh2248ms. Действительная per-page specialization есть,
но в 2MiB adaptive не превосходит best fixed в этом мире; static
даже лучше. Tiny выигрыш ~20% к Walsh fixed на этом workload.

## Independent interleaved paired requests

Чтобы уменьшить bias последовательного запуска arms, ещё новые
seeds22053 mixed48/22057 skew72/22059 dense24, каждый query batch
в случайном, заранее заданном порядке arms, одинаковый request,
отдельные cache, model неизменна. 5 phases, 24 batches/phase,
source correction/mask growth/revoke/single witness.
Каждый arm: 2,477/2,477 scheduled positive +43/43 negative;
строгая same-M source/reference parity.

| Regime | Adaptive2MiB total | Best fixed2MiB geometric | Adaptive256KiB | Fixed Walsh256KiB | Flat |
|---|---:|---:|---:|---:|---:|
| mixed | 924 | 920 Walsh | 1,171 | 1,334 | 518 |
| skew | 599 | 548 dense | 733 | 728 | 546 |
| dense | 1,414 | 1,450 Walsh | 2,247 | 2,478 | 884 |

Across matched batches median paired ratio adaptive2MiB /
best fixed: mixed1.004, sparse1.072, dense1.004 (то есть
практически равенство или медленнее для sparse). Сумма 2MiB
adaptive 2,936.1ms vs hindsight per-world best fixed2,917.2ms
(+0.65%). Tiny adaptive sum 4,151.1 vs fixed Walsh4,539.8
(~8.6% быстрее), median paired ratios mixed.973, sparse.995,
dense.941. Это существенно более осторожная оценка, чем
не-interleaved основная панель. Нельзя утверждать, что adaptive
2MiB превосходит лучший фиксированный режим или flat.
При paired mixed alternating, adaptive2MiB/dense median .368,
adaptive/Walsh .982, tiny adaptive/Walsh .687. Польза выбора
дорогого vs дешёвого transient backend видна, но динамическая
перепланировка не универсальная оптимизация.

## Полная память и отказ/fallback

Свежий isolated process mixed seed22061 и dense seed22063, source
+sole M+planner+selector+geometry cache; zero raw M/pages.
Reachable heap deduplicated Python/NumPy owning object graph,
global modules/BLAS external allocations исключены; RSS и trace
peak отдельно. Все source costs retained.

| World / cap | Adaptive warmed heap B / RSS KiB | Fixed dense | Fixed Walsh | Flat |
|---|---|---|---|---|
| mixed 2MiB | 2,577,939 /50,580 | 4,175,598 /53,616 | 2,569,505 /50,964 | 1,123,990 /43,224 |
| mixed 256KiB | 2,450,934 /51,096 | 2,226,112 /51,200 | 2,481,688 /51,120 | same flat |
| dense 2MiB | 2,646,607 /50,968 | 2,661,934 /50,912 | 2,635,861 /50,844 | 1,014,411 /43,272 |
| dense 256KiB | 1,846,547 /51,468 | 1,591,510 /49,944 | 1,833,808 /51,376 | same flat |

Mixed adaptive2m trace refresh peak6.01MB vs dense8.55MB,
Walsh6.00MB; dense adaptive2m8.50MB vs dense12.26MB,
Walsh8.49MB. Planner metadata included, no hidden free memory.
Actual warmed adaptive cache mixed2m335,417B, tiny211,067;
dense2m1,033,350B, tiny239,908. Capacity not necessarily fully
occupied; exact same ceiling, actual footprint reported separately.

Controlled builder failure probe (fresh held seed22071/73/77,
largest structural page, deliberately injected **geometry-only**
builder failure, source gate untouched). Dense, Walsh and transient
all exact fallback recovered and source verified. Measured whole
single request ~5.07–5.18ms mixed, ~12.99–13.89ms dense,
~1.84–2.25ms sparse; fallback numeric costs ~4.13–4.20,
11.93–12.74 and1.00–1.21ms. Strict work cap1 refused in
~.45–.66ms, no field; metadata cap1 retained0 plan/factor bytes,
transient or exact solve still source-qualified under independent
32MiB work cap. This failure injection not included in held speed
results.

## Воспроизведение

90/90 combined focused CPU tests (8 new adaptive tests, P9/P8/P7
and strict source authority). Test exact source/proposal, no source
read during forecast, cache caps, stale epoch/layout change,
metadata no-plan, strict work refusal, forced fallback, transient
implicit retains zero factor, exact direct only flat, dev/held
separation. Plain JSON raw v1/v2, dev timing data+frozen coefficients,
heterogeneous and paired panels, memory probes, failure data.
Отдельно сохранены v1 source copies как plain text, не runtime.

Run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1:
python -m experiments.knowledge_core_unification.purple_compact_adaptive_jan01.calibrate
(dev fit only, do not refit after evaluating held);
python -m ...purple_compact_adaptive_jan01.benchmark;
python -m ...purple_compact_adaptive_jan01.heterogeneous;
python -m ...purple_compact_adaptive_jan01.paired;
python -m ...purple_compact_adaptive_jan01.memory_probe MODE mixed|dense;
python -m ...purple_compact_adaptive_jan01.failure_probe;
python -m ...purple_compact_adaptive_jan01.collect;
unit module test_adaptive. No runtime, shared types changes,
native organism, GPU or full-repository CI claim.

**Disposition:** retain calibrated layout selection and transient
implicit no-cache arm as detached reference. Strong evidence for
tiny-cache avoidance of expensive dense solve/churn, and selecting
dense on sparse / implicit on dense geometry. Dynamic forecast
versus static selection and best fixed 2MiB does not have robust
held superiority after interleaved comparison; do not activate as
default. Static structural choice or simple workload-conditioned
factor policy may be more cost-effective. Direct packed-flat stays
strongest general address control. Sole-M source authority unchanged.
