# AGN-5B — специализированное считывание ролей, реальный Colab CUDA и границы переносимости

Продолжение [AGN-5A](../agn5_causal_event_geometry/REPORT_RU.md), pinned native base 8024635c78d04458820556ed175eec16661dd384, core release ae1e91ee831f3b5a8c23165aa0ea9434c0699bd1. Нативный код, main, HKB, SLL/ASAP и MESH-веса не изменяются. Работа на свежих synthetic owners; отдельные метки исходной роли считаются объявленной геометрией входа, не самостоятельно приобретённым смыслом.

## 1. Специализация читателя: не смешивать объектно-ролевой контраст с третьим контекстом

AGN-5A доказал, что можно менять идентичность спайков при равном числе, но сходство их направления между разными контекстами было почти нулевым. Из фактически доставленных AGN lanes O/R/C/OR/OC/RC/ORC сравнили full view, специализированный O/R/OR, complement C/OC/RC/ORC и неправильный трёхканальный абляционный контроль C/OC/RC. Не меняем ни фактические контакты, ни общий сенсорный вход: выбираем локальную **интерпретацию** содержимого уже доставленных координат. Никакой реконструкции отсутствующих контактов. Применяется тот же count-neutral search и соответствующий random-control с равным вычислительным пулом, углом и native дозой. В каждом предъявлении actual owner, clock, sensory cue и contact dose совпадают внутри ролевой перестановки. Разные контексты имеют разные сенсорные cue как положительный контроль.

Четыре новых owners, 224 matched role pairs, 4832 actual ticks:

| View | Ролевые различия /224 | Из них равное число | Сравнения ненулевого signed contrast между контекстами | Mean cosine spike | Mean cosine MESH |
|---|---:|---:|---:|---:|---:|
| full | 52 | 50 | 65 | .110 | .086 |
| **role O/R/OR** | 47 | 45 | 63 | **.654** | **.648** |
| context | 47 | 45 | 51 | .017 | .045 |
| wrong lane control | 47 | 45 | 53 | -.007 | -.009 |
| role random search | 24 | 22 | 28 | .471 | .490 |

Все 63 ненулевых role-view сравнений содержат count-neutral contrast. Сравнение mean cosine условно по ненулевым в обоих контекстах; coverage 63 против 65 full, то есть выигрыш не получен простым сокращением числа сравнений. Это существенный физический признак частичной инвариантности к нерелевантному контексту, **не** доказательство универсального понимания ролей: специализация заранее задана существующими типизированными lanes. Нельзя подавлять context complement во всех задачах; требуется раздельное считывание роли и контекста и их дальнейшая причинная интеграция. Дополнительная репликация на другой группе source IDs и новых seeds, а также проверка удержания различимости самих контекстов и собственно learning перечислены ниже в итоговых агрегатах.

## 2. Сравнение более сложных локальных и глобальных механизмов

**Global count event coordination.** Используется детерминированная математика двухстадийного совместного выбора прошедших ограничения local proposals. DP выбирает сумму изменений числа импульсов = 0 глобально в кандидатной и контрольной сетке, строго равный угол внутри каждой пары. Дополнительная по-настоящему выполненная typed diagnostic fork нужна для предварительного сбора независимых pre-soma slots текущих последовательных колонок, так что это **не** уже реализованный однопроходный интерфейс. 4 fresh owners, 2080 реальных ticks, 128 matched pairs: local40 (38 equal count), global40 (38 equal count), local random28 (26), global random27 (25). Не превосходит local search, дополнительный механизм пока не оправдан. Публикуем отрицательный результат и точный DP, без native enable.

**Branchwise view.** FF affinity к nullspace каждой фактически доставленной ветви умножается на native alpha конкретной D1–D7; optional actual per-neuron branch activity [N,7] вводит bounded gating. Первоначальная неверная форма ветвевой активности была отвергнута (не учтена в ticks); исправленный вариант проверен. 4 fresh owners, 2816 actual ticks, 112 pairs: branch29 (3 equal), hybrid33 (5), branchwise32 (6), gated32 (6); matched shams 9/7/9/9, ни одного equal-count. Перенос контактов с сохранённой ролью ветви воспроизводим как эксперимент, но отдельное gating не прибавило здесь измеримой ценности.

**Оптимизация обмена с GPU.** `device_resident_search.py` не копирует полные K×N event/margin arrays на host до выбора; сравнивает скалярные counts/scores на устройстве, отправляет только summaries, near-tie rows и 2 выбранные строки. CPU-подсказка при точном разрешении почти равных scores не меняет candidate objective, а предотвращает артефакт суммирования. 3 CPU owners, 432/432 exact result parity, 816 actual capture ticks; расчётный объём копирования промежуточных event/margin данных 16 773 120→2 266 176 bytes (−86.49%), CPU math ratio .930 (медленнее), поэтому на CPU не включаем. Это не число всей памяти или GPU PCIe передачи; отдельно GPU-измерения.

## 3. Реальный GPU — не симуляция CUDA

Новая OAuth авторизация подтверждена официальным Colab API. Только один выделенный бесплатный Tesla T4 (torch 2.14.1+cu130), actual CUDA preflight с реальной тензорной арифметикой. На том же software image CPU и GPU проверяются независимыми native физическими прогонами; прогоны целыми receipts, timeout/excluded отдельно. Полная физическая топология 8×512=4096 neurons проверена на CUDA, включая native stochastic mode и точную проверку устройства на каждом фактическом tick. Модель/веса и авторизационные материалы не публикуются, только код и компактные receipts.

### Независимая репликация role view и устойчивость контекста

Шесть fresh owners на полностью другой identity/context panel (IDs 8–15 вместо 16–23), размеры 2×32, 4×64, 8×128. 5874 actual ticks, 272 matched pairs. Role-only 48 различий (45 equal count), full49 (46 equal), context49 (46 equal), wrong-lane44 (41 equal). **Средний signed spike cosine между разными контекстами .686 по 67 сравнениям** (full .260/63, wrong-lane .056/51, role random .553/32); не выбор одной удачной seed. Два дополнительных владельца и 1042 actual ticks, 48 role pairs: role-only .595 по 12 ненулевым сравнениям, full -.051, context -.151, wrong -.145. Проверили сами контексты при неизменном порядке участников (144 пары): исходный typed имел 6 spike-distinct и 72 MESH-distinct, role view сохранил **6/6 и 72/72**; не заставляем игнорировать все различия контекстов. Это ограниченная проверка сохранения существующих физических различий, не универсальная семантическая инвариантность.

Четыре A→B observed-role-credit owners, 5128 actual ticks. OLD_A 96/96 native patterns и MESH остались точными, но HELD fixed7/48, afterB7/48, parameter permutation7/48. Не заявляем обучение смыслу, не включаем learned map, несмотря на реальный положительный результат специализированного readout. В пригодном receiver нужно проверить независимые продолжения, EOS и языковые источники.

### CUDA и экономия compute

Matched same-image CPU/GPU 4×64 288 ticks на устройство; CUDA `search_scan` 305 ticks, `screen_native` 185 ticks, full 8×512 stochastic 49 ticks (каждый native CUDA tick независимо device-verified); ещё 8×512 deterministic 58 ticks, bounded phase34, typed/aligned60/sham (у CPU пары тот же seed). Полные, более длинные 8×512 fork sweeps прерваны по заранее заданным тайм-аутам: частичные логи не считаются полными receipts. Native physical trace/checkpoint overhead не равен рабочей latency. На GPU screened vs full actual **48/48** bitwise native parity в квалифицированном matched panel (96/96 local skips, панель без новых событий). Другая GPU capture панель 8×128: **48/48 exact math decisions** и 40/48 отсечённых поисков, comparator rows 5040→984, суммарная math latency 1.84× меньше; CPU той же панели 2.32×. CUDA device-resident search: 52/52 exact, промежуточный объём 4 259 840→459 392 bytes (−89.21%), однако время 0.884× (медленнее); перенос не является единственным узким местом. На 2 дополнительных CPU owners **screen+resident-fast 288/288 exact**, 228/288 skips, 7 188 480→309 184 расчётных bytes, math ratio 2.22×. GPU совместный запуск был под фоновой исследовательской нагрузкой, поэтому все timing numbers инструментальные, не изолированный hardware benchmark.

Stock-native throughput без per-case checkpoint forks, одна физическая презентация/тик, 8×512. Локальный CPU 64 ticks telemetry on/off: 64/64 spike, MESH, final source и route bitwise, медиана 31.015→24.507 ms (−20.98%). Colab CPU также 64/64. Colab GPU on/off 64/64 spike/final/route, MESH bitwise только 33/64; без изоляции нагрузки нельзя утверждать скорость GPU vs CPU; не обещаем ускорение за счёт выключения telemetry на GPU.

## 4. Почему аппаратное устройство меняет реальное состояние организма

Full 4096-cell deterministic-soma owner, seed19017, Colab CPU/GPU один software image, одинаковые native cortical/MESH weight hashes. Нативно сгенерированный VSA sensory cue отличается на GPU максимум на 7.45e−8; поэтому отдельно **зафиксировали CPU-сформированные cues побитово** и перенесли непосредственно на CUDA. После фиксации: одинаковый input hash 64/64, маршруты 64/64, но spike identity лишь **36/64**, spike count38/64, MESH hash3/64, final42/64. Первая смена spike identity на тике4. Два одинаковых закреплённых GPU прогона 64/64 spike/final/count/route совпали, MESH hash18/64; отдельно PyTorch deterministic algorithms режим сохраняет тот же spike/final pattern относительно обычного GPU, но MESH hash5/64. Следовательно, различие устройств не объясняется только округлением входной VSA-проекции; bitwise MESH hash не равен смысловому отличию, учитываем небольшие изменения FP32 и рекурренцию.

Две независимые fresh owners 4×64/8×128, CPU histories побитово одинаковы **до миграции одного из владельцев** на CUDA, потом exact locked one-tick cues. 24 matched physical pairs (472 CPU +24 CUDA history/fork ticks): ни одного различия emitted spikes или comparator sign, однако уже в одинаковом состоянии максимальное различие **g_ampa/basal = 0.08000088**, native raw branch до 7.45e−9, g_tree 9.54e−7, g_nmda 1.19e−7, theta/energy/refractory/down bitwise. Максимальный margin error .06158. Это не просто погрешность 1e−7; совпадает с величиной нативного background event conductance .08. В исходнике `cortex/column.py` фоновые Bernoulli-события вычисляются даже при disabled somatic stochastic flag, через `local_rng.generator_for`, который создаёт потоки отдельно для каждого устройства. В дополнение PV topk у бинарных спайков может по-разному разрешать ties. Абляция common semantic random stream и явного PV tie order — отдельное целевое исследование; без неё нельзя доказать исключительность причины.

Два full 8×512 накопительных trace (exact CPU cues, frozen native weights), 8 физ. тиков на устройство/seed: первый spike divergence на тиках **4 и 3** соответственно. Уже на первом тике базальный conductance отличается примерно на .08, а native dendritic output всего на ~1e−6. После первой смены спайка рекуррентные отличия растут: у seed19017 NMDA после разной активации достигает .1309, margin позже 7.785; seed19121 NMDA достигает .1789. Это локализация **физического механизма** и усиления различий рекурренцией, не доказательство того, что другая карта выбирает более правильный токен. Никакой MESH/SLL/decoder не менялся и языковая генерация не измерялась.

## Evidence snapshot

AGN-5B: **26 589** завершённых actual integrated ticks (25 115 CPU + 1474 CUDA), 59 полных compact receipts; AGN-5A+B = 56 718. 5/5 дополнительных focused regressions (все AGN-5A/B 12/12). Статусы bounded timeouts/ошибок в `compute_status/`, ни один неполный или smoke не учитывается. Same-state initial test корректно отклонён native evaluation ownership при одновременных scope двух владельцев; последовательная эксклюзивная версия успешно прошла обе seed. Не обходить owner guard.

```bash
P=experiments/knowledge_core_unification
A=$P/agn5_causal_event_geometry
B=$P/agn5_role_device_research
WORK=$(mktemp -d)
mkdir -p "$WORK/blue_contact_native/upstream" "$WORK/agn2_native"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
cp "$P/agn2_contact_conditioned/support/native_contact.py" "$WORK/blue_contact_native/"
cp "$P/agn2_contact_conditioned/agn2_native/"*.py "$WORK/agn2_native/"
export PYTHONPATH="$PWD:$WORK:$PWD/$B:$PWD/$A:$PWD/$P/agn4_local_causal:$PWD/$P/agn3_phase_contrast:$PWD/$P/agn4_cycle_followup"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s "$B" -p 'test_*.py' -v
python "$B/aggregate_followup.py" "$B/receipts/"*.json.xz --output "$WORK/aggregate.json"
xz -dc "$B/AGGREGATE.json.xz" | cmp - "$WORK/aggregate.json"
python "$B/view_context.py" --seed 19071 --alternate-panel --output "$WORK/view.json"
python "$B/view_retention.py" --seed 19097 --alternate-panel --short --output "$WORK/retention.json"
python "$B/role_credit_scan.py" --seed 19091 --output "$WORK/credit.json"
python "$B/global_event_scan.py" --seed 18979 --columns 8 --neurons 128 --output "$WORK/global.json"
python "$B/device_scan.py" --seed 18947 --columns 8 --neurons 512 --device cuda --stochastic 1 --quick --output "$WORK/device.json"
python "$B/device_cue_isolation.py" --seed 19017 --device cuda --cue-mode cpu_locked --output "$WORK/locked.json"
python "$B/same_state_device.py" --seed 19067 --columns 4 --neurons 64 --output "$WORK/state.json"
python "$B/cumulative_device_trace.py" --seed 19017 --output "$WORK/cumulative.json"
(cd "$B" && sha256sum -c SHA256SUMS)
```

**Решение:** роль/контекст специализированные views — наиболее перспективный физически обоснованный механизм этого цикла; сохранить context complement и отдельно квалифицировать обученный receiver. Screened exact search — согласованная оптимизация. Global event planner, gated branchwise, observed role-credit и device-resident search без screening пока не улучшают сильные контроли. На уровне аппаратного различия проверять общий stochastic sampling и детерминированное tie handling отдельно от собственно геометрии и semantic interpretation.
