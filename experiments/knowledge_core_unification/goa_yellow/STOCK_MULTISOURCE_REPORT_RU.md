# GOA-YELLOW – actual stock multi-source nested handoff qualification

`test_stock_multisource_optional.py`, CPU opt-in. Свежий deterministic tiny actual Flat fixture (`tests/test_v19_spiking_language.tiny_core()`), seed 20261206, stock Integrated/MoE/OrganismPhysiology, CPU torch 2.14.1+cpu. Небольшой synthetic vocabulary, random in-memory weights, никаких загружаемых моделей/production checkpoints. Пин HKB Ultimate U16 core; тест успешно выполнен на committed GOA-yellow `ceb1108d` и `9f1b9b2a` (архивы исходного GOA package только для scratch). Последний 1/1 test 5.900s, identical aggregate. Не было дополнительных попыток приобретения/подбора seed после отказа: **2/2 predeclared lessons acquired**, оба показаны.

## Реальные stock события приобретения

| Source fixture | Actual stock ticks | Native token updates | Actual observed Event values / eventful | Selected actual Event tick / zone | Own local spikes / Mesh tags | Acquisition |
|---|---:|---:|---:|---:|---:|---|
| Lesson 0, prompt IDs [1,3] | 34 | 5 | 64/14 | 22 / 0 | 32 / 18 | acquired |
| Lesson 1, prompt IDs [4,5] | 34 | 3 | 64/13 | 68 / 1 | 19 / 29 | acquired |

Обе записи созданы существующим stock `knowledge_session(mode='observe')` и `Session.learn_observed` после actual committed lesson. Source 64D построен только из исходного конкретного input; фактический Event берётся объектом из каждой stock session, не реконструируется из Page.event и не создаётся вручную. История acquisition: 68 физических тиков (clock chemistry/cortex 68/68), 8 token updates, 128 actual Event rows, 27 eventful rows. Две отдельные native Page bytes/role addresses/code fingerprints, actual Event keys/objects и stock session identities различны. Это **distinct observed source identity**, не доказательство статистической независимости или семантической корректности.

## Nested handoff

Синтетический HKB Map fixture с entity types A/B/C, positive observed p(a,b), q(b,c); внешний typed law fixture `inner: h←p`, `outer: t←h,q`. Независимая fixture closure проверяет реальные HKB Map lookups и endpoints; source groups остаются двумя явно названными fixture label, не назначаются из геометрии, а stock acquisition не удостоверяет это искусственное соответствие. Успешный envelope: 4 reachable DAG nodes, 2 ordered law applications, 2 exact observed leaf receipts, 64-D input (512 bytes unchanged), две независимые current RoleAddress leases и **6/6 точных нативных role lanes** (object/relation/context на каждый leaf). Actual stock activation source, zones/weights/energy, Page/event/role/field hashes сохраняются; ни один leaf не заменяется вычисленной головой условного закона. Actual source-auth callback проверяет отдельно точный факт, external association handle и observer handle, actual captured Event object, Page и соответствующую stock session. `FIXTURE` origin, execution_permitted=False.

Под одним неподвижным paused parent выполнен успешный preflight и **17/17 rejection controls**. Тест проверяет конкретные причины отказа (не маскирующий всё blanket authority refusal):

| Контроли | Число |
|---|---:|
| Leaf отсутствует, rows/input в неправильном порядке | 3 |
| Чужая source reference, перестановка actual Events, cross-source Event replay | 3 |
| Повтор observer/source receipt между разными leaf records | 2 |
| Чужой lease, actual stale lease после второго acquisition, отдельный stock validate старого lease | 3 |
| Wrong page revision, stale bank revision, role address permutation | 3 |
| Foreign law digest, foreign source group, независимая authority refusal | 3 |

Особенно важна реальная stale проверка: первый lease действительно создан **после первого stock acquisition, до второго**, второй commit увеличивает bank revision; stock `CoordinateView.validate` самостоятельно отказывает прежнему lease (без искусственного изменения банка/события). Новая ordered пара leases корректна; подстановка устаревшего первого lease в nested preflight тоже отказывает. В каждом контроле class-level tick-denial observer запрещает даже попытку вызвать физический tick; после каждой попытки полный hash stock runtime/state/RNG, экспортируемые trainable slots, банк и текущие clocks точно совпадают с paused parent. **0 дополнительных физических тиков** в любой preflight, valid или rejected. Никаких native reads/physical delivery через GOA, никакой активной маршрутизации, HKB write или изменений Blue/Orange/runtime. Условные nested laws и HKB source association — fixture only; production HKB→Page/Event join и external owner epoch service по-прежнему отсутствуют. Не заявляется semantic utility, полноценное speech/EOS или физическое доказательство цепочки.

## Запуск

Как в `STOCK_RUNTIME_OPTIONAL_REPORT_RU.md`; по умолчанию тест explicitly skip, окружение CPU torch и source fixture требуют opt-in. После копирования test в GOA package:

```bash
GOA_RUN_STOCK_NATIVE=1 GOA_HKB_CORE_PATH=/path/to/pinned/hkb/core.py \
GOA_STOCK_TEST_DIR=tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
python -m unittest experiments.knowledge_core_unification.goa_yellow.test_stock_multisource_optional -v
```
