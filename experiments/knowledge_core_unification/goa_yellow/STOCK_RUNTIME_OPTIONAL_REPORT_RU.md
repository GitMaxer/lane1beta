# GOA-YELLOW – actual stock CPU runtime contract, optional qualification

## Среда / воспроизводимость

Исходно cloud Python 3.12 и system 3.13 не содержали torch; GPT-2 assets/production weights отсутствуют. Проверен CPU wheel index; изолированно в scratch установлен `torch==2.14.1+cpu` (пин lock-файла 2.14.1; wheel 196.3 MB), pytest/regex/PyYAML и зависимости, без GPT-2/моделей/чекпойнтов. Основной набор не изменялся. Нативный эксперимент использует **существующий** `tests/test_v19_spiking_language.tiny_core()` (fresh in-memory tiny actual Flat, Integrated, 2×32 MoE, actual OrganismPhysiology, fixture stand-in VSA/vocabulary 32); синтетические исходные слова/IDs, не production model или полноценный словарь. Stock fixture lesson из `test_mesh_recovery_dwell`, fixed seed 20261206, max 128 ticks на этап. Тест выполнен на актуальной GOA-yellow 9d34ece6 (копия текущих Python modules только в scratch), HKB Ultimate U16 exact pinned core. Повторный запуск дал идентичные агрегаты. Никаких изменений runtime, Blue, Orange или других веток.

`test_stock_runtime_optional.py` по умолчанию явно skip: `GOA_RUN_STOCK_NATIVE=1` включает тест без изменений stock поведения; если torch, tiny fixture или exact U16 отсутствуют, явно skip с причиной. Для полного checkout + CPU deps:

```bash
# CPU wheel, не модели
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu
python -m pip install numpy pytest PyYAML regex psutil
GOA_RUN_STOCK_NATIVE=1 GOA_HKB_CORE_PATH=/path/to/pinned/hkb/core.py \
GOA_STOCK_TEST_DIR=tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
python -m unittest experiments.knowledge_core_unification.goa_yellow.test_stock_runtime_optional -v
```

Существующий detached CI не обязан загружать torch: этот тест имеет explicit skip. Отдельная optional CPU job должна использовать full/minimal source checkout с `tests/test_v19_spiking_language.py`, top-level training shims и их source dependencies, а также pinned HKB core; не требуется приватных assets.

## Реально наблюдаемая stock qualification

- **34 actual stock training ticks**, 5 native token updates. Stock `knowledge_session(mode='observe')` сформировал реальное локальное событие; `Session.learn_observed` самостоятельно выбрал его и создал Page. Ни один `Event` не сконструирован тестом. Выбран Event tick22: **32 local spikes, 18 own Mesh tags**, local_delivery true. `Page.event == Event.key`, acquisition source совпадает с Page.code.fingerprint; stock native role lease имеет исходные три RoleAddresses.
- На paused owner chemistry/cortex clocks **34/34**; stock план читается через существующий Window без тиков/finish. Прямой `StockChemistryReader` читает actual separate ATP `(0.9637478179,0.9637885576)` и ADO `(0.0711863357,0.0711078176)`, а не восстанавливает их из произведения energy. Существующий resource cap **100 → 88** логических единиц; повторное считывание подтверждает неизменность clock и bank.
- ExternalAssociationAdapter + NestedNativeGuard проверены с exact actual stock Page и **тем же объектом Event из stock session**. HKB Map создан только как fixture; association/epoch/observer-handle являются явно detached fixture, callback проверяет identity actual captured event. Все три role lanes проходят точную stock preflight. Нет production source authority; `execution_permitted=False`.

Далее две **раздельные последовательные** stock read sessions (не matched causal A/B, разный clock/state), online learning disabled. Actual role receipts сверены через `match_stock_role_plan` и `audit_stock_window` (синтетический graph-owner join явно fixture, реальные stock activations/frames/local Events):

| Stock arm | Actual ticks | Windows | Checked exact delivery rows | Positive dose rows | Actual eventful observations | Positive local Event matches | Matched event-role occurrences |
|---|---:|---:|---:|---:|---:|---:|---:|
| observe | 14 | 3 | 12 | 0 | 6 | 0 | 0 |
| CB | 14 | 3 | 12 | 12 | 3 | 3 | 2 |

24/24 chronological delivery rows verified exact order/source/role/geometry/stock dose fields, 24 actual Event values retained locally (12 per arm), no manual Event creation, zero-dose rows retain base afferent, no deferred lanes; current stock bank fingerprint and decoder SLL projector bitwise unchanged by reads. **62 total actual stock ticks per run**, 0 GOA-launched/authorized ticks and no GOA write. Actual native stock positive CB Event rows not improvement vs observe; different dynamic parents/state, small synthetic vocabulary fixture, no content accuracy, full-vocabulary/natural EOS, learned utility, or independent semantic proof claim. Production HKB Ultimate source→ native acquired Page/Event association and real external owner cut service are still absent. The positive result narrows the blocker to independent source identity and qualified native semantics rather than missing stock runtime API compatibility.
