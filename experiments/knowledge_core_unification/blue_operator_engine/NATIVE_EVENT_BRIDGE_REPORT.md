# BLUE — точная read-only CPU граница physical event → sidecar

**Отдельная проспективная инженерная проверка** после квалификации ZeroGateBinarySketch и устранения dtype confound. Цель: понять, нужно ли дополнительно оптимизировать копирование/validation/support scan на границе native torch zone_spikes и точного NumPy-оператора. Это не внедрение sidecar в HKB/Mesh и не native learning. Результат sidecar не подаётся обратно организму; физический тик и химия выполняются полностью, в том числе при нулевом произведении.

## Контракт NativeEventBridge

Измеряемый вход должен быть PyTorch tensor shape[2,1,128], действительный поддерживаемый dtype, strided layout. Все значения проверяются на **точное** принадлежность {0,1}; нельзя трактовать малые вещественные C координаты как нули. Три режима:

- dense_copy: корректный float64 signed binary CountSketch + always dense circular convolution D512, без zero bypass, с независимой host copy.
- gate_copy: тот же точный binary operator, гарантированный ноль при пустом support любой зоны, независимая host copy.
- gate_view: для CPU, contiguous, NumPy-compatible dtype, без lazy negative/conjugate flags, **только при явно заявленном immediate/exclusive synchronous read**, используется detached NumPy view, помеченный readonly. Местный указатель живёт до возврата функции, bridge его не сохраняет; выход независимые immutable bytes. Не передаём view через deferred/async задачи. Без immediate contract, при noncontiguous, неподдерживаемом NumPy dtype или необходимом device transfer — явно зарегистрированный validated copy fallback. Bfloat16 преобразуется float32 только после точного binary validation в torch (0/1 сохраняются); неподдерживаемые layout/complex/meta отклоняются, не обходя проверку.
- Отдельный detached comparator torch_zero: точный CPU torch.any по support; перед возвратом zero всё равно проверяет оба input на {0,1}. При ненулевых входах используется validated view; не обещается GPU kernel.

Проверки 5/5 unit: byte-exact copy/view, source weakref исчезает (bridge не удерживает tensor), последующая мутация input не меняет output и нет shared memory, readonly view; strided и bfloat16 fallback, отсутствие immediate contract, ошибочный binary даже при пустой другой зоне, wrong shape/complex/meta rejection. В actual live benchmark дополнительно сверяется весь raw physical output bytes, chemistry/RNG, конечный полный owner state. CUDA недоступна, никакого GPU timing или GPU assumption.

Metadata copied_host_bytes — финальная явная host copy, не peak allocation и не стоимость возможных intermediate contiguous/device conversions. CPU float32 native shape занимает1024 bytes/call; view zero extra copy. Static gate D·8=4096 bytes и shared hash tables2304 bytes, никакого кеша результата/знания кроме неизменяемой zero-константы.

## Actual fresh full-tick benchmark

Новые независимые Flat owners 13721/13723; 30 unique BPE IDs каждый, disjoint от всех предыдущих собственных source cohorts. Flat/HMT14 blobs те же, pinned до выполнения. 40 непрерывных full ticks на arm (10 source cues×4 phase bins, alternating AB/BA), **без restore между cues**. Три arm dense_copy/gate_copy/gate_view, 3 repetitions balanced Latin arm order, full initial state+RNG rollback перед каждым arm. Warmup8/40; 96 timed ticks/arm/owner. Реальный clock+1 независимо от sidecar. Actual reader_ns включает вызов bridge, dtype/shape/validation, copy или view, metadata и сам exact operator; audit hashes после timed region.

720 новых фактических физических ticks (2×3×3×40). 240/240 matched triple groups: actual raw spike, combined, Mesh, router, chemical/RNG SHA и sidecar output bytes одинаковы. 6/6 terminal full state matches (одинаковы и между repetitions каждого owner), 20/20 full rollback checks. 82 named weight/gain fields: только два естественно эволюционирующих pyr ip_gain изменены относительно первоначального физического состояния и **одинаковы** для всех arm, прочие80 unchanged. Никакой замены или замораживания естественной динамики.

Actual view path 240/240 (120/owner) — CPU contiguous, 0 fallback, 0 device transfers. 192 timed view calls elimininate196608 explicit host copy bytes относительно gate_copy; все actual 240 view calls —245760 bytes eliminated. Это transient traffic, не storage of knowledge.

| owner | timed/matching source | zero pair | dense_copy mean reader µs | gate_copy mean reader µs | gate_view mean reader µs | gate copy−view mean µs |
|---:|---:|---:|---:|---:|---:|---:|
|13721|96|72|100.118|68.045|78.945|−10.900|
|13723|96|63|113.763|92.386|84.988|+7.398|

Gate как механизм exact zero skip снова выгоден reader относительно сильного corrected float64 dense (но это не physical tick skip). **Zero-copy boundary не даёт устойчивого live reader ускорения относительно validated gate_copy**: первый owner проигрывает, второй выигрывает. Экономия небольшой копии не устраняет validation и dispatch; shared CPU runtime шумен. Median reader copy/view соответственно53.785/59.829µs и73.289/70.420µs, тот же разнонаправленный вывод.

| owner | gate_copy full tick+reader mean ms | gate_view full tick+reader mean ms | paired copy−view mean µs | paired std µs | descriptive 4-tick block resample interval µs |
|---:|---:|---:|---:|---:|---|
|13721|8.542|8.842|−299.982|1268.300|[−636.453,71.159]|
|13723|9.893|10.162|−269.156|3063.325|[−1031.888,455.658]|

Никакого full-system ускорения. Репетируемый source schedule и balanced order не устраняют jitter, описательный интервал включает0. Предыдущий отдельный corrected native sidecar audit имеет no-sidecar context; здесь все три arm вычисляют один текущий exact sidecar D512, no-sidecar не нужен для сравнения boundary.

## Detached genuine raw — где именно копия даёт разницу

Из уже сохранённых real physical arrays: 13411/13417 по880 isolated phasor ticks, и13673/13679 по40 continuous actual no-sidecar ticks (первый rep, не считать repeated arm теми же независимыми traces). 1840 **genuine arrays** с SHA, не синтетические counts; 0 новых физических ticks. Все 1840×4 bridge outputs byte exact; input bytes unchanged. Каждый массив также проверен как явно noncontiguous layout containing те же реальные values; fallback_copy exact1840/1840. Это storage-layout контроль, не новая физическая траектория.

| actual source | n | dense_copy mean case medians µs | gate_copy | gate_view | torch_zero |
|---|---:|---:|---:|---:|---:|
|13411 isolated|880|36.190|17.600|16.516|19.613|
|13417 isolated|880|36.017|17.473|16.478|19.622|
|13673 continuous|40|35.724|21.091|20.019|23.632|
|13679 continuous|40|35.159|18.840|17.882|21.121|

Detached view экономит около1µs/call и1024 bytes copy, но actual full physical pathway этот малый выигрыш не воспроизводит устойчиво. torch_zero path корректен:1371/1840 genuine inputs zero path, 469 view; проверка и dispatch torch дополнительно стоят время. Не рекомендовать torch early-zero по умолчанию. Все 1840 standard arrays view path без fallback; 1840 layout-fallback controls подтверждены отдельно.

## Решение

**Оставить validated copy gate как безопасный стандартный auxiliary operator.** Zero-copy view опционально допустим для явного immediate CPU-exclusive read, если существенна transient allocation pressure, но не заявлять улучшение native reader latency над copy. На этом реальном размере массива выигрыш от avoided copy меньше вариаций runtime. Нельзя использовать readonly NumPy flag как гарантию отсутствия другого concurrent writer; контракт immediate read обязателен. Fallback не отключает проверку бинарности. Не использовать torch_zero раньше validated kernel без нового доказательства эффективности.

Оба положительных результата отделены: exact zero-gated bilinear event reader экономит isolated computation, безопасная view реализация сохраняет те же bytes и убирает explicit copy; **ни один не доказывает ускорение всего организма или полезность downstream HKB**. Перед какой-либо интеграцией нужен actual native causal readout test. Main / multidimensional и runtime defaults не изменялись.

## Reproduction / evidence

Из среды, где import ziwago берётся из exact HMT14 checkout (runtime blobs проверяются) и доступен Blue package:

    PYTHONPATH=$HMT14_RUNTIME_ROOT:$BLUE_REPO_ROOT:$DEPENDENCIES OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.blue_operator_engine.test_native_event_bridge_fast
    PYTHONPATH=$HMT14_RUNTIME_ROOT:$BLUE_REPO_ROOT:$DEPENDENCIES OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.native_event_bridge_fast --assets "$ASSETS_ROOT"

native_event_bridge_evidence_13721.json.xz /13723 — actual tick receipts, native_event_bridge_evidence_detached.json.xz — genuine prior raw audit with path/fallback/time, native_event_bridge_evidence_summary.json — statistics, native_event_bridge_evidence_index.json — SHA paths and unique new ticks. Эти720 новых физических ticks добавляются к предыдущим1440 sidecar ticks; detached reused arrays не добавляются в physical ledger.
