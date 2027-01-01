# BLUE ASAP — Stage 3: реальные синаптические и 7-ветвевые компоненты, A/B/C

После нативных Flat no-go предыдущих этапов взят независимый, меньший физический интерфейс. Не новый Flat, не нативная генерация. Исполнены настоящие классы из `ziwago/` pinned tree `cadfc16ff6c8ab05f25287ca7455eddc26a9dc3e`: `GenesisSynapse`, `DendriticTree(n_branch=7)`, `USNeuronPool`, `CorticalSynapticMesh`. Задача использует авторские независимые noisy HKB-like и CA3-like сигналы; нет утверждения, что входы извлечены из реально приобретённой HKB памяти. Нативные веса дерева и синапса заморожены, обучается один общий диагностический readout четырёх состояний и gate выбора пути. Это физическая проверка взаимодействия существующих компонент в специально выбранном стенде, не симуляция Flat тиков.

## Сравнение при равной геометрии и стоимости

32 клетки получают ток прямой `GenesisSynapse` (proxy global synaptic reader), 32 — выход семиветвевого дерева. Оба имеют 128 входов (два независимых 64D поля), одни и те же fixed parameters, каждая рука с теми же 64 клетками, 16 компонентных шагов на образец, двумя реальными вычислительными путями и одной интегрированной MESH-проекцией; 1028 fitted readout parameters, 5 gate parameters (или 10 midwave), одинаковый inventory. A специализированная: global только HKB-like, дерево только CA3-like; B unified: каждый видит оба отдельных поля, **без смешивания полей в одну 64D геометрию**. C в первых панелях выбирает allocation до физического чтения, не полная требуемая архитектура; в окончательной midwave панели первые 8 шагов unified, следующие 8 выбранная специализация по observed physical history, без нового сброса нейронов и без второго декодирования. Sham переставляет выбор A/B при ровно одинаковом числе выбранных специализаций, укреплённый CAL-context-rule использует один доступный сигнал и выбирает threshold/sign только на CAL.

В matched arms одинаковое число реальных вызовов synapse / dendrite / mesh, одинаковый dense synaptic MAC count (67 108 864 на 1024 HELD), 16 384 held sample-ticks на руку. Эти sample-ticks — 16 настоящих временных обновлений на каждый элемент batched physical component; не счётчик Flat. Dense synapse branch квалифицирован (не менее 45 активных входных колонок, при 128 threshold 35%); dendritic state-dependent операции не заявлены exact full FLOP equivalence. CPU window timings и spikes есть в receipt, не измерены джоули. Gate train/cal extra compute считается отличным от inference price; A/B не обязаны пользоваться fitted gate, поэтому active effective trainable capacity differs despite same parameter inventory. Контроллер видит только диагностические измерения, labels нужны для FIT/CAL offline quality. Случайные независимые source seeds, HELD noise .30 vs FIT/CAL .15, неизвестные комбинации источников, не natural language transfer.

## Результаты

Каждая panel: четыре fresh seeds, 1024 независимых HELD примера. Первый pilot с неполным exact norm matching зарегистрирован отдельно; не считать окончательной квалификацией. Затем fixed row norm sqrt(24) для каждого пути на каждый пример, проверено перед физическим вызовом.

| Панель | A | B | C | Sham | Доп. strong control |
|---|---:|---:|---:|---:|---:|
| Pilot, unequal input norm |498|582|634|556|—|
| Exact norm, новые seeds |447|546|623|513|—|
| Exact norm, fresh stronger control |423|559|567|557|CAL single context rule **587**|
| True unified-first adaptive midwave (A/B/UA/C) |461|548|547|544|fixed UA 534, context rule 514|

**Ключевой результат:** первоначальный +77/1024 у адаптивного allocation с matched norm оказался невоспроизводим как преимущество над сильным CAL rule: 567 vs 587. В наиболее архитектурно близком варианте C реальный физический prefix B/UA/adaptive/rule/sham совпал побитово на всех 4 владельцах; controller использовал первую спайковую волну (rates, half-population Mesh activity, stability) и наблюдаемые diagnostics, выбирая second half. Все 613/1024 selected специализаций matched sham точно. C 547/1024, unified B 548/1024, sham 544/1024. Simple C324 vs B323, complex C223 vs B225; no robust advantage. Это полезный **отрицательный** результат по самостоятельной адаптации, не повод подбирать gate на HELD. В то же время source-specific allocation может влиять на реальный physical readout, поэтому сохранена механика переключения, а не новый дефолт.

Всего опубликовано **311 296 held component-sample-ticks** по 16 fresh component worlds и 4 панелям (включая pilot; одинаковые HELD cases повторяются в arms, не 311 296 независимых примеров). В дополнение к 2468 actual Flat physical ticks предыдущих этапов, но ни в коем случае не складывать с ними как одно число. FIT/CAL/HELD receipts записаны по протоколам; held count подтверждён `verify_component.py`. Не доказаны retention acquired memory, full Flat A/B/C, адаптивная химия и language readout. Для будущего Flat нужен отдельный квалифицированный вход HKB→real synaptic conductance и CA3→dendritic context. Уже имеющийся `hmce/synaptic_readout/bridge.py` содержит `FrozenProjection` на настоящих `GenesisSynapse`, подходящий исходный donor для независимой проверки; он сам не доказывает полноценный language path. Не дублировать аналогичный detached donor sweep; в следующем native этапе использовать только реально выведенную независимую пару источников, не external role oracle.

## Reproduction

```
export PYTHONPATH=/path/to/native/source:/path/to/cpu/torch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python component_architecture_pilot.py > component_architecture_pilot_receipt.json
python component_architecture_norm.py > component_architecture_norm_receipt.json
python component_architecture.py > component_architecture_receipt.json
python component_midwave.py > component_midwave_receipt.json
python verify_component.py component_architecture_pilot_receipt.json component_architecture_norm_receipt.json component_architecture_receipt.json component_midwave_receipt.json
```
