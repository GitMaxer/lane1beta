# PURPLE P8 — единственный компактный носитель M под тем же source Gate

**Исследовательский прототип, не runtime.** Цель — избавиться от
одновременно удерживаемых raw M + compact derivative из P7, не вводя
второй авторитетный источник знания и не ослабляя source-complete доказательство.

## Фиксированный codec-admission contract

CompactGate — отдельный research тип, наследующий неизменные source
Gate.prepare/cancel/commit, существующие OwnerGuard, Incidence,
source Pending и единый directory root. Не меняет список TYPES,
KnowledgeBody, Atlas, общий BodyInterface и старый Gate.
Переопределены только начальная материализация и точный допуск конкретного
фиксированного CompactM.

- Строгий bootstrap сначала независимо проверяет фактические Atlas raw
  records, pin/head, event witness membership, все postings и incidence.
  После этого materialize строит компактные страницы прямо из
  квалифицированных source descriptors. В sole-M режимах **никогда не
  строится и не хранится raw Memory/Page**. Временная FP64 геометрия для
  codec acquisition/solve не является вторым M. OwnerGuard устанавливается
  лишь после успешного исходного source/codec/budget допуска; неуспешный
  исходный cap не захватывает owner.
- CodecPolicy фиксирует predicates, seed, direct-flat или compact
  hybrid/bound, sticky/context layout и независимые структурные/cache
  лимиты. Явно проверяются типы, ширина, размер payload, mask,
  ordinal, proof, digest, допустимый codec tag, конечность и точный
  source-independent decode. Контроль M canonical header содержит
  источник, адреса, маски, provenance, фиксированную геометрию и seal
  страниц. Seal уже включает payload digest, поэтому v2 wire не дублирует
  этот hash; direct packed flat использует один общий фиксированный
  header вместо лишнего envelope каждого адреса. Issuance page pin
  ссылки моделируются отдельными 8B индексами на существующие seal, а
  не вторыми копиями seal. Реальная Python/RSS стоимость измерена отдельно.
- Source-complete допуск: старые immutable page pins проверяются точно;
  временное path-copy применение removed/new slots обязано воспроизвести
  **существующий** единственный authoritative Pending.root. Каждая
  новая страница независимо декодируется, все её поля сопоставляются
  с текущим квалифицированным Atlas (точный mask/ordinal, численный
  TOL 1e-8). Удаление конкурента, новая неверная geometry с правильно
  пересчитанным hash, изменённый payload, invalid codec не получают
  Issued. Незатронутые страницы не хранят второй raw copy.
- M generation не содержит source epoch: если квалифицированное знание
  и его provenance не изменились, compact M digest остаётся тем же.
  Issued связывает явный epoch, generation, root seal, owner и
  идентичность текущей выдачи. Exact replay в том же epoch также
  погашает старый Issued. ReadFrame содержит исходный request SHA
  отдельно от epoch/M/root; ProposalFrame запечатывает запрос, policy
  и конкретное поколение. Одни и те же source факты в разных
  codecs могут иметь разные M и request pins (это правильно).
- Read/propose используют общие типы ReadFrame и ProposalFrame,
  общую численную границу, отдельные factual и geometric lanes.
  Кандидатное извлечение не является правом действия; source factual
  authority остаётся за уже зарегистрированным источником. Старые
  эпохи и pending memory не читаются. Не делается предположений о
  параллельной мутации вне существующего OwnerGuard: его модель
  доверенного single-writer процесса полностью сохранена.
- Combined persistent wire cap включает журнал источников, единый
  directory root, incidence metadata, **единственный** M и его pins.
  Валидный source commit может превысить cap даже при неизменном M;
  тогда source остаётся Pending, прежний M физически удерживается
  только как retired proof, geometry недоступна, повторный допуск
  явным увеличением бюджета. Отдельно в pending учтены уникальные
  старые узлы root (shared nodes не удваиваются). Невалидная частичная
  source транзакция откатывается существующим Gate.
- Geometry factor cache содержит только layout A/dual, planner cache —
  structural columns/condition. Не хранится декодированный факт или
  raw distributed M. Контроль допуска изменённого payload обязателен
  независимо от cache. Самое дорогое в RAM обычно именно geometric
  caches, поэтому добавлены отдельные, жёстко ограниченные абляции.

## Свежие независимые миры и равный полный cap

Сиды 21821/21831/21839, 24 skew / 48 mixed / 72 skew идентичностей,
дополнительный точный дубликат конкурента и заранее зарегистрированная
spare identity. Каждый режим строит **отдельного** владельца из точно тех
же source packets; проверяется равенство journal bytes, source root и epoch
между всеми владельцами. Шесть фаз: исходное состояние, revision, revoke
двух свидетелей, рост маски, single witness (M ещё не изменилось),
второй witness с квалификацией нового факта. Пять режимов:

1. Текущий P7 raw + compact sticky derivative (общий Gate).
2. Sole compact sticky, стандартные 8MiB planner columns / 1MiB decisions,
   8MiB factor cache.
3. Sole compact sticky small-plan: 1MiB columns / 128KiB decisions,
   8MiB factor cache.
4. Sole context-local с small-plan и 2MiB factor cache.
5. Sole strong packed flat: прямое упакованное адресное поле, один
   общий directory header, exact 6-bit ordinal и две независимые
   simplex координаты, без geometry/planner cache.

Одинаковый cap на каждый world вычислен из исходной максимальной
совокупной стоимости и 25% запаса; никакого обучения на будущих
запросах или скрытого target fit. Cap =78,368/232,681/209,514 B.

**Каждый из пяти режимов:** 873/873 точных положительных и
45/45 отрицательных адресных запросов полного корпуса, 162/162
семантических proposal проверки (в том числе многомаршрутные),
108/108 factual/geometry ReadFrame проверок, включая uncertain requests.
Глобальные proposal статусы идентичны: 46 candidate_only, 98 ambiguous
(включая conservative numerical abstain), 18 unknown. Полный состав
кандидатов, source pins, proof, coverage, support, уровень статуса и
выбор совпадают; расстояния отличаются максимум ~3.325e-9, меньше
source tolerance. У raw+compact отдельно проверено, что **сама**
производная compact геометрия содержит всех конкурентов raw reference.
No native Ziwago response/EOS claims.

| Режим | Combined cold wire N24 | N48 | N72 |
|---|---:|---:|---:|
| Raw + compact | 59,418 | 182,868 | 164,335 |
| Sole compact | 49,640 | 139,627 | 140,486 |
| Sole compact small-plan | 49,639 | 139,626 | 140,485 |
| Sole context small | 52,995 | 141,027 | 150,645 |
| Sole packed flat | 50,998 | 139,518 | 144,488 |

В N48 sole compact уменьшает полный wire против raw+derivative на
23.65%; sole flat на 23.70%. Flat чуть компактнее в mixed режиме,
compact меньше в skew; нельзя заявлять универсальное превосходство
одного codec. Source journal+directory+incidence неизменны между
архитектурами; уменьшение не за счёт исключения источников. Raw
authority исходного gate alone остаётся отдельным обязательным
объёмом в P7, но **не** в sole M.

| Режим | Median refresh full, ms | 1/4/16 exact requests, ms | Changed field validation | Source acquisition checks |
|---|---:|---:|---:|---:|
| Raw + compact | 74.32 | 2.11 / 3.85 / 5.72 | 232 | 346 |
| Sole compact | 38.65 | 2.77 / 4.89 / 6.60 | 232 | 232 |
| Sole compact small-plan | 31.03 | 2.83 / 4.83 / 6.58 | 232 | 232 |
| Sole context small | 11.13 | 1.66 / 3.08 / 7.13 | 54 | 54 |
| Sole flat | 11.14 | 1.54 / 2.58 / 5.51 | 9 | 9 |

Median refresh включает общий source commit, compact materialization и
source-complete issue (в raw+compact также raw authority refresh).
Sole M не всегда быстрее адресно: его current() проверяет полный
компактный payload manifest при пакетных чтениях, в P7 authority
проверяет raw generation плюс selected compact page. Не ослабляли
проверку ради скорости. Sticky N72 mask growth 321ms vs raw+compact
337ms, small-plan 634ms (структурная cache pressure), context small
17.92ms и flat13.02ms; ordinary sticky N48 revoke 103ms vs raw+compact
229ms, context43ms, flat13ms. Cold N72 pooled ~8.2s, context188ms,
flat72ms. Контекстная организация и ограниченные cache часто более
важны для эффективности, чем удаление raw M само по себе.

## Фактическая полная память

Отдельный fresh process на каждый режим, seed21851/48 mixed, прогрев
дважды всего корпуса. Reachable heap — de-duplicated sys.getsizeof
всех reachable instance/container данных от Gate/M/coordinator/cache,
включая owning NumPy buffers/base chains и mapping proxies; исключает
modules/classes/functions и внешние BLAS/allocator overhead. Отдельно
измерены Linux RSS, tracemalloc peaks. Source owner heap included,
input fixture вне этого graph. Уже при холодном старте и после refresh
sole-M arms **0 raw M / 0 raw Page / 0 raw signal bytes**; P7
сохраняет 1 raw M, 15 raw pages, 30,720 raw signal bytes. Compact
numeric payload 5,893B (pooled) или 6,917B (context); geometry
scratch/caches не считались source values.

| Режим | Warm combined wire B | Warm reachable heap B | Warm RSS KiB | Refresh traced peak B |
|---|---:|---:|---:|---:|
| Raw authority alone | 164,996 | 1,130,938 | 44,468 | 3,014,909 |
| Raw + compact | 182,807 | 17,034,245 | 73,036 | 22,576,763 |
| Sole compact same caches | 139,603 | 16,968,859 | 73,820 | 22,461,342 |
| Sole compact small-plan | 139,602 | 9,493,031 | 66,592 | 14,990,655 |
| Sole context small | 141,003 | 4,182,940 | 52,000 | 7,574,508 |
| Sole flat | 139,494 | 1,123,844 | 43,416 | 2,692,306 |

Удаление raw M действительно уменьшает wire ~43KB и устраняет весь
raw signal retention, но при тех же геометрических cache **всего ~65KB
(0.38%) reachable heap**; RSS может даже быть немного больше из-за
allocator state. Small-plan снижает heap на ~44.3%, context+small
на ~75.4% относительно raw+compact (RSS ~28.8% ниже). Flat остаётся
существенно дешевле по фактической heap/RSS и не нуждается в factor
cache. Контекстная геометрия 2MiB factor cache в mixed корпусе имеет
17 misses /5 hits/13 evictions, потому не обещаем выигрыша во всех
пакетных запросах.

## Tight combined cap and pending/reissue

Свежие миры: seed21871 N48 mixed и 21879 N72 skew. Cap откалиброван
на max стоимости двух полных sole carriers только исходного source
inventory, затем всё построено заново на независимых одинаковых
владельцах; никаких будущих фактов при выборе cap.

- N48 cap139,951B: sole compact139,951B и sole flat139,842B допущены;
  raw authority alone165,344B уже превышает cap, P7 raw+compact
  bootstrap отказал. Single witness (без нового квалифицированного
  факта) увеличил полную стоимость sole compact до141,248B и flat
  до141,139B. Оба исходных Issued retired, source valid pending,
  geometry pending_memory; explicit +4096B retry успешно выдал оба
  неизменившихся M под новым epoch.
- N72 cap144,428B: sole compact140,426B и sole flat144,428B допущены;
  raw authority alone146,084B, P7 bootstrap отказал. Single witness
  увеличил стоимость compact до141,241B — новый epoch допущен
  под старым cap; flat145,723B — корректный pending refusal и
  успешный explicit +4096B retry. Во всех случаях sole M generation
  не изменялась от единственного неквалифицированного witness.

Это доказанный на конкретном corpus случай, когда отсутствие raw copy
делает полную source-qualified memory возможной под тем же жестким
serialized cap. Не обещание абсолютной экономии RSS: выше показана
разница RAM из-за геометрических cache.

## Отказы и итоговая независимая перепроверка

73/73 совместных CPU tests (новый fixed codec gate + P6/P7 + common
source-complete suite), включая raw Memory.acquire запрещён
mock-ом в sole bootstrap, shared TYPES не изменён; отсутствие и
подавление конкурентного адреса с валидным hash, malformed codec /
truncated payload / чужой policy, Atlas event-index corruption,
exact prior content pins, новый epoch с тем же M/root, idempotent
replay, request distinction, реальный исходный cap crossed by valid
single-witness source, явный retry, bootstrap failure не устанавливает
guard, частичная source rollback, cache layout mask growth, bounded
context cache, strong flat under same Gate.
Независимый final guard replay seed21861/36 mixed: все пять режимов
219/219 положительных +15/15 отрицательных, 54/54 candidate proposals
и 36/36 read-frame checks. Основной timing panel использует final
v2 wire и cache policies; дополнительные строгие type/cache guards
проверены в независимом final replay. Raw initial format panel
сохранён отдельно как исторический контроль, не смешан с final.

## Воспроизведение

В repo root с OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MKL_NUM_THREADS=1: python -m
experiments.knowledge_core_unification.purple_compact_sole_jan01.benchmark;
python -m ...purple_compact_sole_jan01.heap_probe MODE для raw_authority,
raw_plus_compact, sole_compact, sole_compact_smallplan, sole_context_small,
sole_flat; python -m ...purple_compact_sole_jan01.tight_budget;
python -m ...purple_compact_sole_jan01.collect; тест test_gate.
Все raw результаты, включая отдельный replay и heap objects, — plain JSON.
Никаких runtime, изменённых shared authority типов, GPU, native Ziwago
обучения, полного CI или внешней криптографической гарантии.

**Disposition:** sole compact M исследовательски снимает обязательную
дублированную raw distributed память и удерживает единственный
source-complete Gate. Выигрыш по полному wire и repair latency реален
относительно прежнего raw+compact, но geometric scratch/cache доминирует
в RAM. Удерживать отдельный codec gate как опциональную research ветку;
flat остаётся сильнейшим адресным контролем. Context/small-cache
показывает более перспективный путь для будущей distributed памяти,
если она затем даст отдельно доказанную реляционную/композиционную пользу.
