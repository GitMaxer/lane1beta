# PURPLE Wave11 — геометрически адаптивные страницы единственного CompactM

## Вывод

**Условный инженерный кандидат, не default.** На независимом плотном мире при одинаковом абсолютном лимите источника+M, одинаковом лимите сырой структуры и равных модельных cache bytes адаптивная разбивка улучшила обусловленность, Cold build, чтение и особенно локальную ревизию. Разреженный и смешанный миры выбрали фактически уже существующую контекстную разбивку: дополнительного универсального преимущества нет. Сильный независимый packed-flat остаётся быстрее и компактнее. Это свидетельство оптимизации геометрического носителя, не доказательство улучшения нативного ответа или обучения.

## Механизм

- `planner.py`: полная исходная (не affine-only) целочисленная Walsh Gram матрица `AᵀA` через знак-связанные XOR спектры, с нормировкой и консервативной eigenvalue margin. Сохраняет собственный `LIMIT` исходной геометрии, проверяет ordinal systematic anchors и полную bound-геометрию. Адрес, ширина, маска, seed, режим — единственные входы геометрического решения. Proof bytes нужны только для оценки сериализованного каталога, не для отбора знаний. Никакого декодированного содержимого в кэше.
- Детерминированное семейство разделений: последовательность адресов, сортировка внутри контекста по плотности, сортировка по плотности; пороги числа facets 4/8/16/24/40/56/96/112, с и без контекстной границы. Выбор из допустимых 256/512 и hybrid/bound; высокий запас уже допустимого hybrid позволяет пропустить bound той же ширины, узкие группы не тестируют 512 при пригодной 256. Парето по raw serialized cost и структурной оценке вычисления/локальности/condition. Это ограниченный эвристический поиск, не доказанный глобальный оптимум. В частности, предварительная нижняя оценка ширины использует CAP даже для одиночной страницы; в тесном бюджете возможен консервативный отказ, даже если иной перебор нашёл бы решение. Сохранён `exhaustive_frontier` как локальный диагностический контроль, не путь default.
- Модель effort использует только rank/число facets, width, число контекстов, условность и стоимость локального изменения. Параметры фиксированы после dev: 15% reserve начального raw layout (с честной попыткой полного cap при несовместимости), condition-margin 4 при локальной изменённой маске, max 12 slots на кандидата, 256 slots/domain, 4096 options, 2048 Pareto states, pair-cache 256KiB, decision-cache 128KiB, рабочий численный array cap 4MiB. Счётчик peak_work — максимальный *запрошенный*, не обязательно принятый рабочий размер; 20 крупных кандидатов в mixed/dense отклонены по cap, не допущены. Модель известного численного рабочего массива не заменяет RSS/BLAS peak.
- Локальная ревизия: byte-identical old pages остаются теми же объектами; те же address/mask обновляют только payload; изменённая маска сохраняет старую layout при полном exact condition<=4; иначе перестраивается только затронутая область. Местный бюджет сначала ограничен прежней стоимостью затронутых страниц плюс стоимость новых slots; расширение разрешено только если нет допустимой разбивки. При невозможности локального плана предусмотрен явный глобальный repack, а если он невозможен — pending/refusal. В основном holdout repack не потребовался ни разу.
- `StructuralGate` — отдельный research-only bootstrap поверх существующих `OwnerGuard`, `Incidence`, `Pending`, `CompactM`, `CompactIssued`, `verify`, `issue`. Единственный ledger и единственная CompactM, без второго raw M, без monkey-patch TYPES. `StructuralSession` явно принимает только этот точный класс Gate, наследует неизменённые Walsh read/proposal checks, а не обходит проверку. Сохраняется epoch отдельно от M digest/генерации, proof/source root/request identity. Original source coverage, all competing slots, exact field, ordinal/support, ambiguity/refusal — через ранее опубликованные gates.

## Дизайн и независимость эксперимента

Development v1 seeds 22311/22313/22317; v2 22321/22323/22327; final v3 22391/22393/22397. Старые исходные `*_v1.txt`, `*_v2.txt` и результаты не удалены. V1 показал нежелательные повторные splits: sparse refresh299ms против context69, mixed395 против126, dense97 против134. V2 добавил reserve/condition repair, но mixed всё ещё мог потратить reserve на локальные splits и global repack. V3 ввёл local replacement allowance, заморозил policy до held. Dev v3 суммарные 8 фаз, read/refresh (ms): sparse adaptive797/105 vs context798/96; mixed1147/134 vs1117/163; dense1269/178 vs1510/272. Не все gains стабильны.

HOLDOUT seeds 22331 (72 skew), 22337 (48 mixed), 22339 (24 dense), независимые owners каждой стратегии. В каждой — 17 фаз: bootstrap, 12 детерминированных локальных ревизий (рост/сокращение маски, value changes в разнесённых контекстах), отзыв, один свидетель (epoch растёт при неизменном M/source root), квалификация второго, повторное приобретение ранее отозванного адреса. Две независимые source-группы red/blue. Все arms получают идентичные операции, source dumps и root seals должны совпадать. На каждом этапе полная независимая аудит-выборка, 24 timed batches 1/4/16 в перемешанном порядке arms, local/context-shift и uniform запросы, 3 семантических предложения с равными competitor/proof/support/coverage/status/distance. Контроль packed-flat тот же sole CompactGate и строгий источник, не словарь oracle. Все геометрические arms используют одинаковый portable Walsh reader cache 1664KiB + planner cap 384KiB = 2MiB modeled retained geometry budget. Baseline planner унаследован (column/decision 256/128KiB), глобальные зависимости и Python heap отдельно измерены. Одинаковый structural layout cap 45632/33152/51392B (packed-flat не требует raw geometric bytes); одинаковый absolute combined cap 219100/205557/238370B, вычисляемый *только* из исходной стоимости фиксированных controls ×1.4+8192 до транзакций. Это **одинаковый лимит**, не искусственное равенство фактического RSS. Физические RSS/heap отдельным panel ниже. No held outcomes используются для структуры/бюджета.

## Held результаты

Каждый из 4 arms: **2496/2496** полных положительных полей, **105/105** отрицательных, **8069/8069** положительных scheduled reads, **499/499** отрицательных, **153/153** semantic proposal comparisons. Ни одного ошибочно допущенного поля, все root/epoch совпали. Все старые qualified tickets отозваны при pending; локально неизменённые pages сохранены 100%. Source data synthetic, но actual HKB owners/Atlas observations, real issuer, no mocked answers. Нативный организм/GPU/EOS не проверялись.

Суммарные времена wall CPU, ms; сборка включает source verification, refresh включает source commit, materialization и issue. Однопоточный BLAS, shared cloud host, без гарантий задержек.

| мир | arm | cold | read | proposals | refresh | initial→final pages | max cond initial→worst | combined bytes initial→final |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| skew72 | sticky | 9214 | 3054 | 257 | 1617 | 2→4 | 26.74→26.74 | 140489→155242 |
| | context | 282 | 2112 | 209 | 300 | 12→14 | 2.42→2.61 | 150649→164378 |
| | adaptive | 623 | 2154 | 223 | 276 | 12→14 | 2.42→2.61 | 150648→164377 |
| | flat | 76 | 1480 | 202 | 230 | 73→74 | 1 | 144491→157764 |
| mixed48 | sticky | 3110 | 3176 | 144 | 1041 | 4→6 | 23.35→26.52 | 139574→158631 |
| | context | 434 | 2423 | 144 | 448 | 8→10 | 10.47→11.26 | 140975→160032 |
| | adaptive | 507 | 2409 | 142 | 480 | 8→10 | 10.47→11.26 | 140974→160031 |
| | flat | 73 | 1356 | 101 | 197 | 49→50 | 1 | 139465→157196 |
| dense24 | sticky | 670 | 3515 | 412 | 933 | 12→13 | 10.58→10.78 | 163388→206619 |
| | context | 682 | 3316 | 314 | 915 | 12→13 | 9.03→9.46 | 164413→207644 |
| | adaptive | **400** | **3009** | **314** | **433** | 19→20 | **5.18→6.38** | 163227→207178 |
| | flat | 95 | 1920 | 222 | 218 | 25→26 | 1 | 157870→200164 |

Dense: 19×256 hybrid вместо 7×256 +5×512 hybrid context, −9.3% read, −52.7% refresh, −41.4% cold vs context. 34 source captures versus 50, unaffected object identity 289/289 vs177/177 (различное число страниц), zero repack. Sparse/mixed selected context-like layouts; extra planning overhead там не окупается. Raw layout bytes adaptive 34635/23720/42870 vs context 34635/23720/38704; **actual** compressed dense combined чуть ниже context, но выше flat. Adaptive dense пересекает пять границ контекста (смешение scope/time/role/predicate по-прежнему запрещено), context 0. Поэтому locality preference может проиграть чистому контексту при другом workload; нет утверждения универсальной лучшей структуры. Planner actual cold 469/325/169ms; geometry candidate builds 113/126/109 including later churn, actual memo model 12.7/14.1/12.2KB, final pair 261.3/262.0/140.8KB. Mixed/dense refused 20 large Gram candidates each; dense 2 condition rejects. Все исходные поля остаются точными; no lower source threshold.

## Hard total cap / pending

Fresh 22411/22413/22417; fixed actual packed-flat initial cost = 1.0x. At 1.0x flat admitted full inventory all 3; only sticky also admitted skew. Context/adaptive both refused all three; no partial fields silently admitted. At 1.04x adaptive admits mixed/dense; context dense still refuses. At 1.10x all arms admit all 3. Thus absolute tiny cap is not solved by geometric planner. Every admitted arm underwent source-only single witness; all initial exact-flat-cap cases went pending and reissued only with measured needed cap; dense sticky/adaptive at 1.04x also pending. No source stale result returned. Budget is durable source+M+directory+incidence+page pins, while planner/decoder cache and RSS are separate measured resources. No assertion actual full process fits wire cap.

## Whole memory: independent process per mode

Fresh independent mixed36 seed22401 / dense18 seed22403, one sole CompactM, no raw M/pages. Reachable heap counts gate+cache+planner and owned arrays, RSS actual process, tracemalloc actual Python peak (not external BLAS storage). Numbers bytes / KiB.

| regime | arm | cold trace peak | warm heap | warm RSS KiB | refresh trace peak | refresh heap |
|---|---|---:|---:|---:|---:|---:|
| mixed | sticky | 16660205 | 1755580 | 52872 | 7047138 | 1948222 |
| | context | 8375723 | 1358703 | 48900 | 4814513 | 1431525 |
| | adaptive | 3893635 | 1442663 | 44412 | 3633587 | 1494248 |
| | flat | 2167805 | 854238 | 41112 | 2325886 | 882935 |
| dense | sticky | 15665413 | 1915627 | 50296 | 5687787 | 1988541 |
| | context | 13633962 | 1811092 | 50008 | 5460442 | 1883922 |
| | adaptive | 4100489 | 1520739 | 45140 | 4206675 | 1609058 |
| | flat | 2325243 | 773836 | 41200 | 2488372 | 806495 |

Independent dense cold traced peak −70%, warmed heap −16%, RSS −9.7% against context, but independent traced three-revision total339ms vs context240ms (state size/trace instrumentation and candidate path influence; not robust everywhere). Mixed warm heap slightly above context despite lower process RSS. All memory controls exclude module/function global heap from reachable metric; RSS captures global allocator cache but shared base cost. Strong flat remains best.

## Tests and reproducibility

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest experiments.knowledge_core_unification.purple_compact_structure_jan01.test_structure
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_structure_jan01.benchmark
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_structure_jan01.tight_budget
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m experiments.knowledge_core_unification.purple_compact_structure_jan01.memory_probe adaptive dense
```

89/89 focused combined tests passed. Seven new tests: full Walsh Gram vs dense SVD conditions, source-qualified fields, local object identity, stale and pending exact refusal/reissue, omitted source slot refusal, numeric/domain/structural cap refusal, proof-independent geometry cache. Raw JSON includes all phases, sampled timing, semantic error, exact manifests and measured resources. `collect.py` regenerates `summary.json`. No runtime/default, main or multidimensional changes. Next scientific gate: independent replication of dense advantage at larger/finer domains, complete planner bound including transient Python memory, actual source/mesh pipeline, and a stronger near-minimum actual wire layout under tight cap, rather than promoting from this result alone.
