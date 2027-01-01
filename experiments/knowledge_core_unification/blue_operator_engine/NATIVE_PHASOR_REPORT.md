# BLUE — Physical transport of Spiking Phasor C schedules

## Protocol (before physical results)

Исследуется только транспорт фазового сигнала реальной физической сетью Flat/HMT14. Нет teacher token, нет обучения внутри организма, нет доказательства автономного семантического знания. Читаемость входного фазового паттерна проверяется **внешним offline ridge**, обученным по фактически поданным событиям и фактически зарегистрированным спайкам. Эта метка описывает поданный физический сигнал, а не знание, приобретённое организмом.

- C=24 real object +24 relation +16 context, всего 64 real =32 packed complex channels. Реальные нативные BPE/SDR, независимые FIT/CAL/HELD IDs. На owner 18 FIT /8 CAL /18 HELD, каждый source три ранее не использованных в этом owner token ID.
- Углы комплексных каналов в каждой роли сортируются стабильным способом, rank-бины 0–3. Это преднамеренно **lossy** фазовое представление: амплитуда и величина углов теряются, сохраняется только локальный ранговый порядок. В каждом из четырёх окон 3+3+2=8 событий, каждый канал один раз за цикл.
- Фиксированные геометрические A/B: некоммутирующие локальные перестановки каналов + целочисленные фазовые сдвиги (grid) в каждой роли. Проверяется точное последовательное/скомпилированное event-domain AB/BA и обратное преобразование к rank-бинам. Обратимость операторов не делает исходную C→rank-проекцию обратимой.
- A/B имеют одинаковое элементарное множество событий (каждый из 32 каналов один раз), равную статическую сумму и четыре такта; могут иметь разные группы событий по тактам. **Не утверждается, что это чистая перестановка одних и тех же whole-tick vectors или изолированный тест порядка времени.** Порядок операторов изменяет конкретную фазовую траекторию. 
- Каждому источнику соответствует общий фактический HMT64 якорь из штатного `compute_stimulus_vec64`. Проецируется на нечётные компоненты и нормируется, фазовые pulse — на чётные. На каждом такте `y = cos(0.22)*anchor + sin(0.22)*pulse`, L2=1, угол 0.22 rad. Это контролируемая подача на вход реального организма, не нативный механизм фазового кодирования.
- Пять arms: AB, BA, sham_AB, sham_BA (независимая перестановка внутри роли для каждого источника, сохраняется по-bin количество и полный элементарный event multiset), static (усреднённое направление pulse повторяется 4 раза, нормируется до единичного, одинаковый L2 и угол; 32 ненулевых против 8 у фазового, поэтому не равная разреженность).
- 4 последовательных вызова реального `_single_tick_cortical_step` на точном HMT14 overlay (integrated.py git blob `644ca0a5cdceb30d2744518e03688272de9d9a60`), физический и кортикальный clock должны оба увеличитьcя на 1. Online learning disabled. Exact snapshot/RNG rollback перед каждым source×arm, затем final rollback; измеряется zone_spikes, combined_spikes, mesh_activity (когда доступно), actual presented_input, зональные ATP/ADO и latency.
- Offline ridge: FIT только на native signals соответствующей arm, regularization выбирается независимо на CAL, HELD не обучает. Tick-wise ridge воспроизводит active channels по текущему neuronal signal, top3/3/2 per role; отдельно trajectory/pool/final native features прогнозируют весь 4×32 паттерн. Истинная транспортная модель AB+BA проверяется на истинных held labels, shuffled actual signals с исходными labels и static с исходными labels; независимый sham fit на собственные shuffled labels — контроль переносимости arbitrary balanced cue, не доказательство привилегии геометрии. FIT-only intercept prior оценивает отсутствие сигнала; chance 8/32 события за полный цикл.

## First owner 13411 (880 committed physical ticks)

Owner fresh physical state, though numeric seed 13411 used in a separate detached zero-tick source extraction; 13417 was previously synthetic HKB seed. The present native owners are separately initialized, independently restored; no claim that seed integers are globally unseen.

All 44/44 AB/BA event schedules differ; input FP32 static sum error **0**, max norm error 1.76e-8, max angle error 7.64e-8. Whole-tick pulse multiset equality 0/44. Actual binary zone spikes differ in 2/44 trajectory and pooled signals, 0/44 final and first; 0/18 held trajectories differ. Each arm eventful only second tick: 44/176 eventful; median 239/256 zone spikes on the single eventful tick, near saturation. Actual combined/mesh signal differentiates 44/44 trajectories/pooled/final but 0/44 first, including 18/18 HELD; median trajectory L1 0.032085. These continuous differences alone do not prove recoverable phase information.

Native spike tick ridge held **282/1152 correct events**, fit-only prior 288, opposite and sham-as-true and static-as-true all 282; trajectory ridge 295/1152 vs prior301 and all controls295. Mesh tick ridge294/1152 versus prior288, but opposite/sham/static all294. No specific transport advantage. Endpoint ATP difference AB/BA in 14/44 source pairs, median L1 zero; ADO differences44/44 but median L1 only3.68e-8. This owner is a negative decoding result despite continuous internal sensitivity.

The direct one-tick native output's optional `presented_input` field was absent. Its raw call input is pinned; additional fixed instrumentation replay will check actual cortical `zone_event_frames.router_input` on first FIT and HELD sources without changing protocol or qualifying on those cases.

## Независимое повторение и итог 2 owner

**1 760 committed CPU physical ticks**, ровно 2×44 source×5 arms×4 ticks, **442 точных rollback исходного runtime/RNG** (перед каждой arm и финальный rollback на owner), 264 непересекающихся между всеми FIT/CAL/HELD и owner BPE ID. В каждой source bank все SDR уникальны. Source extraction не двигала физические clocks; все импульсы поданы с выключенным online learning. Wall time owners ~500 и531 s включает дорогой полный state/RNG digest перед каждым условием/источником и post-owner digest, не только время физического тика.

Второй физический owner 13417 воспроизвёл первый: spike trajectories/pool различимы только 3/44, held0/18, first/final0/44. Actual continuous mesh/combined различимы 44/44 trajectory/pool/final и held18/18, first0/44. Все пять arms снова eventful только один из четырёх тактов. Входные AB/BA phase-patterns88/88 различны, static sum FP32 точно одинаковый; max L2 norm error2.17e-8, max angle error1.08e-7. Whole-tick pulse-vector multiset совпал в0/88, поэтому нельзя переносить вывод на pure timing order-only.

| Actual signal | AB/BA trajectory different /88 | Pool /88 | Final /88 | First /88 | Held trajectory /36 |
|---|---:|---:|---:|---:|---:|
| zone_spikes |5|5|0|0|0|
| combined_spikes |88|88|88|0|36|
| mesh_activity |88|88|88|0|36|

Медианы trajectory L1 continuous signal 0.032085 /0.030574 на двух owners; final L1 0.005825/0.005569. В обоих случаях zone spike trajectory median L1=0. ATP AB/BA endpoints различимы29/88, median L1 zero; ADO88/88, median L1 3.68e-8 и4.75e-8. Это малые физические эффекты, не доказанная независимая причина.

### Native→offline recovered phase events, HELD

Две owners ×18 HELD ×2 paired AB/BA ×4 ticks ×8 events = **2 304 active event labels** для каждой строки. Chance 576/2304, fit-only prior может отклоняться. Выбор регуляции отдельно на CAL; никакого HELD tuning. Во всех сравнениях "opposite" использует тот же физический AB сигнал, но BA labels, и наоборот. "Sham actual" отдельное FIT/CAL обучение на реальных sham labels, а не сопоставление со скрытой правильной геометрией.

| Measured signal/readout | True matched | Opposite labels | Sham as true | Static as true | Sham actual (own fit) | FIT-only prior |
|---|---:|---:|---:|---:|---:|---:|
| binary spikes / tick |571|571|571|571|579|576|
| binary spikes / trajectory |600|600|600|599|600|602|
| binary spikes / pool |601|601|601|600|600|602|
| binary spikes / final |602|602|602|602|568|602|
| combined or mesh / tick |599|598|599|600|582|576|
| combined or mesh / trajectory |599|601|600|596|576|602|
| combined or mesh / pool |621|622|620|616|591|602|
| combined or mesh / final |601|600|603|595|576|602|

**Отрицательный результат подтверждён:** непрерывная реакция не переносит фазовую информацию специфически. Лучший численный mesh pooled621/2304 против prior602, но противоположная фаза622 и shuffled620; это не специфическая причинная читаемость. Binary spike decode не выигрывает против prior; held AB/BA спайки вообще не различаются. Даже отдельное обучение ridge на arbitrary shuffled timing не устанавливает положительный transport gain.

Медианные physical tick latency per arm (мс): owner13411 AB8.296, BA8.328, sham_AB8.104, sham_BA8.349, static8.221; owner13417 AB8.339, BA8.435, sham_AB8.458, sham_BA8.814, static8.396. Это время полного прямого native tick с предварительно построенными pulses, без построения C/phase, snapshot, digest или offline calculation; не значимое доказательство ускорения.

**Решение:** фазообразный event-domain operator математически допустим в библиотеке, но данный 4-bin physical ingress не квалифицирован. Возможная локализация: в четыре такта stock-loop почти всегда один почти массовый spike burst, три такта без зональных событий; изменения остаются в непрерывной динамике Mesh, не преобразуются в устойчивый различимый фазовый код. Не считать это уникальной доказанной причиной без отдельного причинного вмешательства. Не менять длительность/силу/точку входа по результату HELD задним числом.

### Reproduce

Из parent workspace (не checkout cwd, иначе локальный package может перекрыть overlay):

```bash
PYTHONPATH=/path/to/hmt14-overlay:/path/to/deps:/path/to/checkout \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m experiments.knowledge_core_unification.blue_operator_engine.test_native_phasor_transport
PYTHONPATH=/path/to/hmt14-overlay:/path/to/deps:/path/to/checkout \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m experiments.knowledge_core_unification.blue_operator_engine.native_phasor_transport \
 --assets /path/to/blue17_assets --out native_phasor_evidence.xz
```

5/5 contract tests pass. Первоначальная попытка старта из checkout cwd отказалась на точной integrated blob preflight, **0 physical ticks**; корректный повтор использовал точный HMT14. `native_phasor_evidence.xz` содержит полные lossless FP32 arrays (zone_spikes, combined, mesh, actual chemistry), source h, schedules, actual supplied pulses, per-tick timing/clock/label and owner receipts. `native_phasor_evidence_summary.json` reanalysis добавляет opposite-label and per-channel phase accuracy controls из тех же raw receipts (**0 новых тактов**), без изменения первичного native run.

## Instrumentation-only replay: real cortical ingress

Дополнительные **80 physical ticks** (первый FIT и HELD каждого owner; все пять прежних arms, 4 такта, 22 точных rollback). Точные исходные source/pulse, state и RNG fingerprints совпали с первым опытом. Больше не обучаем или переквалифицируем кандидаты; только фиксированный повтор для получения фактического `ZoneEventFrame.router_input`.

Primary receipt replay bitwise parity: **80/80 zone_spikes, 80/80 combined_spikes, 80/80 mesh_activity, 80/80 ATP, 80/80 ADO**. Это подтверждает, что instrumentation не изменила физический результат. Реальный router-вектор не равен supplied unit cue (max L∞ difference .4104): stock organism преобразует сигнал до Cortex. На четырёх fixed pairs:

| Owner / source | Native router L2 first→last | AB/BA router delta / supplied sequence L2 | Direction cosine | Router pooled AB/BA L2 |
|---|---:|---:|---:|---:|
|13411 FIT|.04258→.14398|1.7783%|.95281|.002855|
|13411 HELD|.04167→.14138|1.7741%|.95072|.003954|
|13417 FIT|.04191→.14260|1.7008%|.95606|.003115|
|13417 HELD|.03722→.12818|1.6946%|.94793|.003303|

**Существенная локализация:** до реального Cortex фазовый AB/BA contrast ослаблен примерно в 56–59 раз по L2, оставаясь в близком направлении. Даже идеально равный статический pooled input на внешнем входе не означает равный pooled router state (динамическая интеграция). Поэтому matching относится к supplied native entry и не доказан внутри; его ослабление вместе с одной почти насыщенной зональной пачкой делает ожидаемую читаемую фазовую передачу неустойчивой в данном протоколе. Это измеренная диагностика, но не доказательство уникальной причины; исправление требует отдельного контролируемого физического эксперимента на точке после преобразования, без постоянного увеличения амплитуды или изменения main по этому отрицательному результату.

Воспроизведение фиксированного audit (после primary), тот же PYTHONPATH и CPU caps:

```bash
python -m experiments.knowledge_core_unification.blue_operator_engine.native_phasor_transport \
 --assets /path/to/blue17_assets --audit-existing native_phasor_evidence.xz \
 --out native_phasor_evidence_router_audit.xz
```

`native_phasor_evidence_router_audit.xz` — lossless actual router arrays and exact parity per tick, `native_phasor_evidence_router_summary.json` — aggregate and source-pair geometry. **Всего: 1 840 committed physical ticks, 464 exact rollbacks, 5/5 contract tests**, 1760 primary +80 instrumentation; analysis/reanalysis/fixture and timing-only snapshot overhead check did not advance physical clocks.
