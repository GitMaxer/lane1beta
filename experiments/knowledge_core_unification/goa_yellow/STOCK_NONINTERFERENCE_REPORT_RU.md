# GOA-YELLOW – controlled actual stock non-interference A/B

`test_stock_noninterference_optional.py` – отдельная opt-in CPU проверка того, что detached GOA envelope/source/chemistry preflight **не изменяет** реальные stock физические вычисления. Не активирует GOA в native, не доказывает полезность вывода/семантики, не выдаёт production source authority.

## Строгий общий parent

Использован существующий tiny actual Flat fixture (`tests/test_v19_spiking_language.tiny_core()`), свежие in-memory weights, synthetic small vocabulary, actual Integrated/MoE/OrganismPhysiology, CPU torch 2.14.1+cpu, seed 20261206. Stock `observe` lesson приобретает одну native Page за **34 физических тика** и 5 native token updates; Event берётся из фактической stock session (`spikes>0`, own Mesh tags>0), никогда не конструируется тестом. Источник строится только из исходного fixture input. HKB Ultimate U16 exact pinned Map содержит отдельный синтетический fixture fact: acquisition его не удостоверяет. Association и owner cut остаются явными `FIXTURE`, а все execution flags false.

Первоначальная проверка двух заново построенных owners показала одинаковые bank/weights и actual stock frame receipts, но полные runtime hashes различались. Поэтому этот вариант **не** принят как strict comparison. Вместо него выполнено клонирование полного `export_runtime_state()` в RAM и строгое `load_runtime_state(...remove_missing_attributes=True)` после каждого arm. Полный hash runtime (включает global/owner RNG, Cortex, SLL, chemistry, все snapshot fields) совпадает побитово с исходным parent после восстановления; bank fingerprint, exported native trainable slots, source/lease, chemistry/cortex clocks совпадают независимо. Нет сохранённых checkpoints/weights. Ни один результат A/B не принимается при несовпадении full parent pin.

- **A:** исходный stock CB role session, без GOA graph/source/resource preflight.
- Восстановление exact parent.
- **B:** сначала detached envelope/current proof replay + ExternalAssociationAdapter + NestedNativeGuard + actual ResourceLease. Дополнительно три отдельные tamper preflight (ошибочный activation source, observer receipt, scope) обязаны отказать без исполнения. Внутри всех четырёх предварительных процедур class-level tick-denial observer запрещает даже попытку вызвать физический tick; после каждой проверен exact full parent, weight/bank/source pins и часы. Valid preflight cap 100→88 логических единиц. Затем **тот же** stock CB mode, source/lease, budget, prompt, max tokens, seed/state; GOA ничего не исполняет и не изменяет stock firing. Текущий prospective paused plan не считается обещанием будущей доставки; фактические stock plans обоих arms сравниваются отдельно.

## Результат

Два повтора на committed packages 9d34ece6 и `ceb1108d` дали одинаковый результат; текущий committed archive test 1/1 за 4.177 s. В каждом run **62 actual stock ticks** (34 acquisition + 14 A + 14 B; restored branches считаются как фактически исполненные), 0 GOA/preflight ticks. Все 14 вызовов `life.tick` каждого arm зафиксированы симметричным read-only observer (включая 2 query-preparation ticks вне role windows), каждый вызов реально продвинул оба clock на 1; существенного скрытого speculative tick count нет в этой fixture.

| Проверка | A | B | Сверка |
|---|---:|---:|---|
| Полный начальный runtime + RNG | exact parent | exact parent | equal |
| Actual tick calls / actual event frames | 14/14 | 14/14 | 14/14 exact typed hashes |
| Role windows / ordered delivery rows | 3/12 | 3/12 | complete receipt exact |
| Positive native dose rows | 12 | 12 | exact doses, role/source, afferents |
| Actual local Event values / eventful | 12/6 | 12/6 | complete Event content exact |
| Stock activation features/source/energy/weights | observed | observed | exact feature bytes and metadata |
| Per-tick chemical snapshots (ATP/ADO/load/global phase) + post-tick pools | observed | observed | exact hashes |
| Physical tick frames (spikes, Mesh/final source, actual afferents, router input, zones) | observed | observed | exact hashes |
| Full stock generation result | output | output | exact, исключён только wall-clock `latency_ms` |
| Final full runtime + RNG, bank, clock, exported native trainable slots | current | current | exact; bank/weights also equal initial |
| 3 tamper rejection controls + 1 valid preflight | — | 0 ticks / unchanged parent | pass |

Тест восстанавливает parent после B и проверяет его digest повторно. Raw tensor bytes не экспортировались и не сохранялись; только текущие компактные hashes/aggregate counts. Нативное сравнение полностью идентично по наблюдаемому эффекту; это **не улучшение** качества знания, речи, спайковой пластичности или семантики. Small synthetic vocabulary / token budget, не full-vocab natural EOS. Нет производственного HKB→Page/Event join или реального external monotonic epoch service. Ничего не менялось в native/default code или upstream.

## Запуск

Как в `STOCK_RUNTIME_OPTIONAL_REPORT_RU.md`; `GOA_RUN_STOCK_NATIVE=1`, CPU torch, full checkout existing stock fixture and exact U16 source; default detached CI явно skip. После копирования test в GOA package:

```bash
GOA_RUN_STOCK_NATIVE=1 GOA_HKB_CORE_PATH=/path/to/pinned/hkb/core.py \
GOA_STOCK_TEST_DIR=tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
python -m unittest experiments.knowledge_core_unification.goa_yellow.test_stock_noninterference_optional -v
```
