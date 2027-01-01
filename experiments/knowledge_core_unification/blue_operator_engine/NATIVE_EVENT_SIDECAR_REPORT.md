# BLUE — точный binary sidecar на полном физическом тике Flat/HMT14

**Новый фактический CPU эксперимент.** В отличие от detached source-spike аудита, здесь каждый раз вызывается настоящий _single_tick_cortical_step и затем измеряется стоимость одного вспомогательного signed TensorSketch по только что измеренным current zone_spikes. Результат sidecar **не передаётся обратно организму**, не используется для управления HKB/пластичностью, не пропускает даже silent физический тик. Это тест read-only sidecar, а не обучение или причинное изменение мыслительного процесса.

## Контракт и контроль dtype

Сильный baseline: DenseBinarySidecar проверяет binary shape/values двух зон, получает реальные ненулевые индексы, строит signed CountSketch (активным амплитудам1 соответствует непосредственно знак hash), выполняет dense circular convolution D=512 каждый tick. Gate: ZeroGateBinarySketch(mode='dense') с тем же точным signed CountSketch, но если хотя бы один support пуст, возвращает неизменяемый математический zero vector, не вычисляет свёртку. Оба arm включают detached CPU copy реального zone_spikes и validation/support scan. Никаких cached pair tables. Общие hash tables 2304 bytes, gate дополнительно только zero output D×8=4096 bytes.

**Важная найденная ошибка сравнения, не ошибка математической геометрии:** NumPy weighted bincount(empty indices) возвращает int64, даже когда nonempty returns float64. np.convolve на int64 zero arrays существенно медленнее чем тот же точный float64 convolution: отдельная диагностика D512 ~104.6µs vs24.3µs. Первоначальный baseline не нормализовал dtype, поэтому молчаливые physical ticks искусственно штрафовали dense. Исправление: перед dense convolution обе CountSketch корзины явно float64 (astype(copy=False)), включая empty support. Старые receipts сохраняем как предварительные, **не используем для количественного вывода о скорости**. Повторный prospective protocol — два новых owner и новые source IDs, 4/4 unit tests, включая тест dtype и byte-exact dense/gate на нулевых/разреженных/плотных binary input.

## Протокол

Exact runtime blobs проверены до вызовов:
- integrated HMT14 644ca0a5cdceb30d2744518e03688272de9d9a60
- Flat 7d4d69a8e5e44d7882ed2fc177b017af73b5f449
- harmonic_microzones 6a656b7ed04d290d66e8826d429f752ed67ea060

CPU torch 2.9.1+cpu, 1 thread, GPU не используется. Flat 2 зоны×128 каналов, genuine native BPE SDR → HMT → C, 10 новых источников по три unique BPE ID на owner. Источники disjoint между owner, предварительными owner и ранее использованными source support/sparsify/phasor cohorts. Четыре действительных фазовых cue каждого источника из native_phasor_transport construct, чередование AB/BA. **40 непрерывных физических ticks на arm**, без restore между источниками. Это важное отличие от предыдущей isolated four-tick trace: организм продолжает собственную динамику, поэтому не все bursts насыщены и нули не обязаны быть 75%.

3 arm: no_sidecar (контекст физической стоимости), strong dense_binary, zero_gate. 3 repetitions с balanced Latin order: каждый arm один раз на каждой позиции. Перед каждым arm full initial snapshot + explicit torch/python/numpy RNG restored, SHA verified. После arm full runtime snapshot и 82 именованных weight/gain paths digest. Первые8 из40 ticks каждого arm исключены из timing summaries (32×3=96 timed ticks/arm/owner). Каждое выполнение проверяет physical clock+1, cortical clock+1 даже при zero gate, и сравнивает raw spikes, combined, Mesh, actual router, chemistry snapshot SHA и RNG SHA на соответствующем tick. После sidecar сравниваются original zone_spike bytes с копией. Dense/gate sidecar f64 bytes сравниваются exact на каждом paired tick. Полный final runtime SHA сравнивается для всех arm/reps, не только W.

Preliminary 13661/13669: 720 новых actual ticks, complete, parity exact; dtype-confounded timing archived separately. Corrected fresh 13673/13679: ещё720 actual ticks, complete, independent prospective protocol. Итого **1440 новых actual physical ticks** (не считать повторное чтение receipts как новые ticks). Отдельно ранее detached аудит использовал 1760 source ticks selector, здесь они не включены как новые.

## Результат корректного сравнения

Corrected owners: 720 ticks =2×3×3×40. По 120 matched three-arm physical tick groups/owner: total240/240 raw physical/spike/combined/Mesh/router, chemistry SHA, RNG SHA exact. 240/240 matched dense/gate output f64 bytes exact. 6/6 full terminal group matches, одинаковый terminal digest также между repetitions каждого owner. 20/20 full rollback+RNG checks (10/owner, включая final restore). 82 именованных weight/gain fields: только два pyr ip_gain изменяются в ходе естественных физических ticks относительно первоначального состояния, **идентично во всех трёх arm**; остальные80 полей, включая W, unchanged. Это не внешнее замораживание физиологии/нейрохимии, а exact paired state evolution.

Preliminary owners также дают 240/240 paired dense/gate/physical/chem/RNG, 6/6 terminal matches, 20/20 rollback checks; timing не используется как корректный comparator.

### Непрерывный поток не равен isolated burst fixture

У13673 16/40 ticks имеют ненулевой support обеих зон (eventful диапазон total3…256), у13679 13/40 (14…256). После warmup 57/96 и66/96 exact zero pair ticks соответственно. Zero pair означает **хотя бы одна зона не имеет spikes**; в отдельных случаях другая зона ещё содержит 1–3 spikes. Организм и chemistry продолжают весь tick, sidecar математически равен нулю, но мы не считаем весь физический сигнал пустым.

| Corrected owner | timed pair cases | zero pair | dense mean sidecar µs | gate mean µs | gain | dense/gate median µs |
|---:|---:|---:|---:|---:|---:|---:|
|13673|96|57|137.416|95.091|30.8%|139.388/84.131|
|13679|96|66|150.325|81.305|45.9%|133.044/61.577|

Sidecar time включает genuine observed torch output CPU conversion/copy, binary check, support scans, exact binding; audit SHA выполняется вне timed window. Paired reader mean benefit 42.325µs /69.019µs. По strata (mean ус), чтобы не скрывать, откуда выигрыш:
- 13673 zero pair:136.830→65.480; eventful138.271→138.368 (нейтрально/слегка хуже).
- 13679 zero pair:151.651→59.866; eventful147.406→128.471 (variable; нет отдельного универсального eventful-ускорения).

96 dense calls ×D²=25 165 824 mathematical convolution products/owner. Gate 10 223 616 и7 864 320 — −59.375%/−68.75%. Один и тот же signed-hash budget, fold and validation costs записаны в receipts; не аппаратные MAC/energy измерения.

### Full physical tick+sidecar — не доказан системный выигрыш

| owner | no-sidecar physical mean ms | dense tick+reader mean ms | gate tick+reader mean ms | paired dense−gate mean µs | paired std µs | descriptive 4-tick block resample interval µs |
|---:|---:|---:|---:|---:|---:|---|
|13673|11.143|10.861|10.965|−104.871|2452.318|[−911.959,701.314]|
|13679|10.542|12.364|11.042|1322.121|8725.760|[−610.890,2800.685]|

Противоположный знак среднего full latency между owners, variation физических тиков значительно превышает эффект sidecar. Per-rep paired mean13673 [+1067.6,+179.3,−1561.5]µs;13679 [+1869.7,−1205.1,+3301.8]µs. Descriptive paired block-resampling (4 ticks) учитывает локальные группы, но не делает 3 reps/2 owners независимыми системными trials. No-sidecar даёт контекст реальной tick latency, не используется как oracle. **Не заявляем ускорение полного организма.** Подтверждён только изолированный read-only sidecar gain под actual continuous physical stream, с exact physical parity. Даже если reader оптимизация полезна, нельзя пропускать или сокращать другие физиологические операции.

## Доставка / воспроизводимость

native_event_sidecar_evidence_13661.json.xz /13669 — полный preliminary ledger; native_event_sidecar_evidence_summary_prelim.json. Corrected 13673/13679 — новые exact physical receipts; native_event_sidecar_evidence_summary.json. Per-tick exact array bytes/shapes/dtypes/SHA, input schedule, physical/cortical clocks, chemistry/RNG, raw latency, operation ledger и terminal digest. Индекс native_event_sidecar_evidence_index.json SHA-256 и отдельные 720/720 ticks.

Запуск в среде, где import ziwago берётся из checkout точного HMT14 (проверяются blobs; не shadow-им runtime более старым cwd):

    PYTHONPATH=$HMT14_RUNTIME_ROOT:$BLUE_REPO_ROOT:$DEPENDENCIES OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.blue_operator_engine.test_native_event_sidecar_speed
    PYTHONPATH=$HMT14_RUNTIME_ROOT:$BLUE_REPO_ROOT:$DEPENDENCIES OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.native_event_sidecar_speed --assets "$ASSETS_ROOT"

Optional --protocol preliminary воспроизводит исходный int64 empty-bincount confound; это **не recommended timing protocol**. До actual sidecar integration в организм нужна отдельная проверка, влияет ли вообще выбранный pair operator на полезный downstream signal, без вмешательства в clock/chemistry и с native causal controls. Данная работа не меняет defaults, main или multidimensional.
