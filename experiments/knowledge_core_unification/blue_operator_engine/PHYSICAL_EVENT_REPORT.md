# BLUE — точная событийная геометрия на реальных zone_spikes

**Отдельный вычислительный аудит, не новый нативный эксперимент.** Входы — actual Flat/HMT14 physical zone_spikes из эксперимента Blue native_phasor_transport (selector), shape [2,1,128], float32, ровно 0/1. Каждый массив восстановлен из genuine base64 bytes, SHA-256 и измеренный spike_count проверены. Проверены четыре последовательных физических и cortical clocks каждого изолированного окна и exact rollback owner. Не синтезируем векторы из counts, не вызываем физические тики. Родительский native_phasor_evidence.xz содержит actual исходные записи; в нашем аудите также сохранены все binary bitstreams и SHA их исходных little-endian float32 bytes. У 13411 880/880 bitstreams восстанавливают оригинальные байты точно.

Первый owner 13411, initial 068534df8ca8042ea2c26934776e1e9a6ea4ea893c493f67c29cc434aee4bfca; source SDR 75972ff318c4d6112f63cf39774461bb17eaa55de376719d2321e4d91ecd548b; integrated blob 644ca0a5cdceb30d2744518e03688272de9d9a60; SHA-256 исходного native файла на момент чтения fb41c69bab574922bdb2a3a74272b15b9742e873a12b45a9b4decb1c0caa8e49. 44 source ×5 arms ×4 ticks =880 измеренных исходных ticks; наших новых физических тактов **0**.

## Реальный характер потока

У первого owner 660/880 (=75%) полностью silent. Остальные 220 — ровно второй тик каждого четырёхтикового окна. Суммарная eventful support 237–242/256, median239/256 (93.36%); полные зоны median119/128 и120/128. Нет режима устойчивого малочисленного firing на данном fixture; поток чередует silence и практически насыщенное событие. Это принципиально отличается от ранее измеренных плотных, вещественных C h. Nonbinary combined/mesh не используются для binary kernel.

В каждом вычислительном сравнении одинаковые реальные x,y, hash tables, input/output widths. Основная пара — две реальные физические зоны по128 каналов. Дополнительно две фиксированные contiguous half-zone пары по64 каналов: это только экспериментальные локальные срезы, не утверждение о natural microzone структуре. D64/128/256/512 для full; D32/64/256 для local. 10 panels ×880 genuine inputs =8800 detached cases/owner.

## Алгоритмы

1. Exact active событийная signed hashing свёртка, dense direct circular convolution, direct active pair scatter, cached pair table (память отдельно), FFT как численный контроль (не integer-exact по float roundoff).
2. **BinaryEventSketch**: если x/y равен нулю, точный TensorSketch равен нулю. Release cached immutable zero. Если почти все координаты1, использовать sparse complement. Для dx=1−x, dy=1−y:
   
   S(x,y)=S(1,1)−S(dx,1)−S(x,dy).
   
   Все операции точные над целочисленными signed hash counts, без FFT и без потери реального firing. Статические all-on CountSketch x/y и соответствующий результат занимают +3D·8 bytes; включая zero-константу реализация +4D·8. Это не кеш ответа/знания.
3. **ZeroGateBinarySketch** — сильный минимальный вариант: проверяет оба binary input, сканирует левый support; если пустой, правый support даже не извлекает (оба входа уже провалидированы). Иначе точный signed CountSketch действительно активных адресов напрямую из ±1 hash sign (не нужны умножения на амплитуду1). Далее обычная dense/event/direct свёртка. Только неизменяемый zero vector +D·8 bytes, никаких all-on/pair cache.
4. Streaming текущего двухзонного состояния и отдельный prefix accumulator внутри одного measured 4-tick окна. **Нельзя** соединять последовательно фактические окна разных откатов owner. Prefix no-op возвращает точное прежнее значение при отсутствии новых событий; если накопленные counts>1, generic exact direct (binary gate не применим). Ни один из этих режимов не означает нативно доказанную recurrent interaction.

## Первое физическое свидетельство: точность и отрицательные результаты

8800/8800 случаев 13411: все integer backend outputs точно равны по значениям explicit signed outer reference (np.array_equal). FFT max |error|1.42e−14. Все current/prefix stream outputs и обе конечные rebase операции точно совпали с full recompute. 5/5 unit tests (вместе с более поздним минимальным gate). Чисто вычислительная арифметика, не native learning.

Комплемент действительно снижает product count в насыщенном состоянии, но **не** ускоряет отдельный eventful вызов против сильной dense/FFT реализации.

| Full actual two-zone output D | eventful count | active event products | complement products | direct input pairs | eventful median complement µs | dense | FFT |
|---:|---:|---:|---:|---:|---:|---:|---:|
|64|220|425895|139809|3144191|28.333|12.318|19.374|
|128|220|1037274|228420|3144191|30.385|13.530|20.325|
|256|220|1690306|337361|3144191|33.811|17.607|21.908|
|512|220|2220268|383060|3144191|38.813|30.931|25.278|

D512 complement −82.75% vs активная событийная свёртка, но dense/FFT всё ещё быстрее при таком Python/NumPy runtime. Суммарный выигрыш арифметики не является аппаратным измерением энергии. Event count = число ненулевых CountSketch bucket pairs, dense = D², direct = active source pairs; complement — сумма actual correction kernel products. Fold adds и FFT complex bins учитываются отдельно. CachedPairScatter additional bytes full128×128=131072; local64×64=32768, а не сопоставимый по памяти режим.

Current-tick streaming exact, но переход silence→burst и burst→silence обе дорогие. В каждой панели generic current delta products **ровно 2×** fresh active-event products. Например, D512: 4 440 536 vs2 220 268; нет малых изменений. Prefix (накопление внутри окна, не рекуррентный readout) имеет 660/880 неизменённых шагов, generic delta products 1/3 fresh prefix event products. Все 220/220 windows: pooled prefix sketch совпал с суммой per-tick sketches; lagged pair (& предыдущий тик) нулевой во всех880/880, поскольку реальный burst один. Это отрицательная граница на данном fixture: никаких доказательств временного связывания между разными фазами.

## Предварительный положительный timing: exact минимальный zero gate (dtype confound, исправление ниже)

В отдельном audit минимальный gate проверен на тех же исходных actual массивов (не новые физические тики). Backend policy выбран **только** по source FIT 13411 (18 sources), по сумме medians на этом split. CAL8 и HELD18 source не участвуют. Во всех10 panels FIT выбрал gate_dense. Compare: FIT-best fixed exact no-cache (event/dense/direct), дополнительный strongest fixed включая cached/FFT. FFT не допускается strict integer-exact policy. Каждая строка — среднее per-case measured medians (пять измерений после двух warmup), включает binary validation, support scans и сами свёртки; не native tick latency.

| Full-zone D | 13411 HELD cases | exact gate mean µs | prior FIT best fixed no-cache µs | improvement | median eventful/silent gate µs |
|---:|---:|---:|---:|---:|---:|
|64|360|8.371|11.945|−29.9%|14.232/6.374|
|128|360|8.762|16.608|−47.2%|15.728/6.360|
|256|360|9.804|23.606|−58.5%|19.855/6.400|
|512|360|13.931|25.263|−44.9%|32.980/6.550|

Все 3600/3600 HELD across views точны. На half64/32/64/256 предварительная экономия против fixed no-cache 23.6–34.7%. **Эти timing числа предварительные из-за dtype confound; исправленное сравнение ниже.** Положительный выигрыш за счёт **отсутствия вычисления при реально нулевом физическом сигнале**, не за счёт приближённого обрезания или ускорения насыщенного события. Strict dense gate на eventful может быть медленнее fixed dense из-за validation/support overhead. При реальной частоте входных событий, отличной от measured owner, скорость должна проверяться заново. Никаких выводов о GPU/Loihi energy.

Для prefix-only exact накопления внутри отдельных окон применён также minimal gate. На 13411 HELD 270/360 no-op; D64 prefix shortcut mean13.478µs vs fresh dense12.251 (выигрыша нет), D512 prefix20.192 vs fresh dense56.405 или fresh gate30.110 (есть detached выигрыш в этом особом одно-burst окне). Нельзя переносить этот результат на непрерывную динамику, где C/zone counts меняются каждый тик или нейромедиаторное состояние изменяет резонанс даже при silence.

## Reproduction

Из checkout:

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -m unittest -v experiments.knowledge_core_unification.blue_operator_engine.test_tensor_physical_events
    python -m experiments.knowledge_core_unification.blue_operator_engine.tensor_physical_events --source experiments/knowledge_core_unification/blue_operator_engine/native_phasor_evidence.xz --seeds 13411 --out experiments/knowledge_core_unification/blue_operator_engine/physical_event_evidence_13411.json.xz
    python -m experiments.knowledge_core_unification.blue_operator_engine.tensor_physical_events --seeds 13411 --minimal --out experiments/knowledge_core_unification/blue_operator_engine/physical_event_evidence_minimal_13411.json.xz
    python -m experiments.knowledge_core_unification.blue_operator_engine.tensor_physical_events --compare experiments/knowledge_core_unification/blue_operator_engine/physical_event_evidence_minimal_13411.json.xz --out experiments/knowledge_core_unification/blue_operator_engine/physical_event_evidence_policy_13411.json.xz

Исходный physical stream SHA/clock, actual binary bitstreams, raw detached timings, exact output hashes, actual product counts и per-window stream receipts в compressed evidence. Второй независимый owner 13417 завершён в уже запущенном selector исследовании; его результаты в следующем разделе.

## Независимое подтверждение 13417 (actual source; timing предварительный до dtype исправления)

Raw owner 13417 из полного файла двух владельцев, SHA-256 6f53b2aa62c68e6b64757b5e90a9c14d09a1ca7afb959b82550322b1300e2d9f. Initial da33680dce8d533db8ace8c23fc0a76ab7d957c30f9b4667d9113dbcde8d1899, SDR source 001401b4827e6cd0b929b72db8eb5f0707f323cd84fddc44018cb9fc99ea6b40. 880 genuine measured source ticks, наш CPU аудит **0** новых ticks. Суммарно 1760 ранее измеренных selector ticks, не суммировать повторное чтение с native ledger. Оба владельца: 1320/1760 silent, 440 eventful одного и того же второго тика. 13417 eventful support 237–243/256, median239. Оба исходных owner дают 1760/1760 packbits→original float32 bytes SHA exact.

17 600/17 600 full backend detached cases двух owners; 17 600/17 600 отдельных minimal gate detached cases на тех же входах (не дополнительные source ticks); 17 600/17 600 stream cases точны. Все точные integer kernels равны по значениям, max FFT roundoff не превышает1.42e−14. 13417 самостоятельно подтверждает отрицательное latency для sparse complement: D512 event products2 248 541→375 780 (−83.29%), но median eventful complement37.300µs, dense30.896, FFT25.202. Current delta 4 497 082 products против свежих2 248 541; prefix delta2 248 541 vs fresh prefix6 745 623. Все 220/220 windows снова: prefix exact = сумма tick sketches, лаговые пары нулевые. Независимый owner не приносит нового случая межфазного взаимодействия.

Политика **не переобучена**. FIT 13411 gate_dense для всех10 panels; 13417 весь owner (даже его внутренний FIT) теперь независимый HOLD от выбора backend. Ни одна строка второго owner не участвует в выборе. Exact gate8 800/8 800. 13411 FIT-best fixed no-cache сравнение — фиксированное, а не oracle по тесту; дополнительный strongest fixed incl cached/FFT выбирался тем же FIT и отдельно указан.

| Full-zone D | Independent actual inputs/panel | exact gate mean µs | FIT-best fixed no-cache µs | FIT-best incl cached/FFT µs | reduction vs fixed no-cache | eventful/silent gate median µs |
|---:|---:|---:|---:|---:|---:|---:|
|64|880|8.628|12.398|12.398|30.41%|14.466/6.489|
|128|880|8.997|17.057|17.057|47.25%|16.134/6.469|
|256|880|10.150|24.627|21.524|58.79%|20.140/6.510|
|512|880|13.552|24.957|24.957|45.70%|33.365/6.534|

Half-zone fixed local panels подтверждают 24.09–35.79% mean detached reduction. Exact gate выигрывает также против FIT-best fixed incl charged cached/FFT во всех10 panels. Gate FFT может быть численно быстрее на512, но не принят strict exact policy. Порог должен зависеть от наблюдённой частоты silence: на каждом **eventful** tick validation/support может добавлять overhead и gate_dense не всегда быстрее bare dense. Здесь 75% реального silence делает общий выигрыш устойчивым.

Prefix-only minimal gate: 660/880 no-op и exact prefix880/880/panel. D64 prefix shortcut mean14.858 vs fresh dense13.878 (не выигрыш), D512 prefix21.332 vs fresh dense55.985/fresh minimal gate29.904. В отдельных local panels cached fresh быстрее prefix shortcut, так что универсальная рекомендация кэшировать prefix отсутствует.

## Рекомендация

**Qualified detached candidate: ZeroGateBinarySketch(mode='dense')** для конкретной операции двулинейного связывания двух векторов, которые уже являются гарантированными binary physical zone events. Не применять к плотным вещественным C h, не присваивать роль «нет знания» silence и **не пропускать нативный физический тик, CA3, Mesh, нейрохимию, пластичность или HKB read** на основании нулевого результата этого математического произведения. Ноль у отдельного event pair kernel ничего не говорит об остальных механизмах организма.

Static overhead только D·8 bytes (+512…4096 для full D64…512), хеши 9(p+q)=2304 bytes full 128+128. Complement all-on+zero static 4D·8 (2048…16384), cached full-pair+131072 bytes. Binary signed count исключает source amplitude multiply; ledger фиксирует active hash records, отдельно validation p+q и support p либо p+q, actual backend product count, fold additions. Current generic streaming state full D512=2p·8+3D·8=14336 bytes, prefix shortcut state2p·8+D·8=6144 плюс gate cache. Это память NumPy arrays и арифметические counts, не hardware RAM/ISA/energy замер.

Положительный результат резко отличается от отрицательной sparsification плотных C: у реальных binary spike arrays есть genuine exact zeros, которые можно использовать без потери геометрии. Независимые actual traces достаточно подтверждают вычислительный контракт для следующей опциональной интеграционной проверки на нативном контуре. Они ещё не показывают улучшение полноценного physical tick или native learning, и не оправдывают отключение любых физиологических механизмов.

Дополнительное воспроизведение второго owner и pinned calibration:

    python -m experiments.knowledge_core_unification.blue_operator_engine.tensor_physical_events --seeds 13417 --out experiments/knowledge_core_unification/blue_operator_engine/physical_event_evidence_13417.json.xz
    python -m experiments.knowledge_core_unification.blue_operator_engine.tensor_physical_events --seeds 13417 --minimal --out experiments/knowledge_core_unification/blue_operator_engine/physical_event_evidence_minimal_13417.json.xz
    python -m experiments.knowledge_core_unification.blue_operator_engine.tensor_physical_events --compare experiments/knowledge_core_unification/blue_operator_engine/physical_event_evidence_minimal_13411.json.xz experiments/knowledge_core_unification/blue_operator_engine/physical_event_evidence_minimal_13417.json.xz --out experiments/knowledge_core_unification/blue_operator_engine/physical_event_evidence_policy.json.xz

physical_event_evidence_index.json — SHA-256/размеры всех аудитов и case counts. Аудит 13411 был произведён до append второго owner; source-file SHA отличается, но raw per-tick hashes и owner pin сохранены. 5/5 unit tests. Публикация только в Blue; пакет не меняет defaults.

## Существенное исправление timing comparator: dtype-стабильный baseline

В проспективном full-tick sidecar исследовании обнаружен confound: NumPy weighted bincount при пустых indices возвращает int64, в остальных случаях float64. Dense np.convolve на полностью нулевом int64 массиве D512 в отдельной диагностике ~104.6µs против float64~24.3µs. Поэтому предыдущие fixed dense timings на silence **предварительные**, exact output parity и реальные support/clock measurements по-прежнему действительны. Blue research _count теперь всегда float64; архив исходных timing receipts не изменён.

Выполнен отдельный corrected detached rerun на настоящих тех же 13411/13417 raw binary arrays (0 новых физических ticks), baseline ungated_dense_binary_float64: exact binary ±1 hash gather без лишнего амплитудного multiply, оба CountSketch явно float64, без zero shortcut. Это более сильный и dtype-stable exact baseline. Снова fit только 13411 FIT, второй owner independent, никаких ответов/меток.

| Full-zone D | 13411 HELD gate/fixed mean µs | reduction | independent13417 gate/fixed mean µs | reduction | FIT-best fixed exact |
|---:|---:|---:|---:|---:|---|
|64|9.075/14.155|35.89%|9.612/15.195|36.74%|dense_f64|
|128|13.698/23.323|41.27%|10.040/17.175|41.54%|dense_f64|
|256|13.311/25.065|46.89%|11.814/22.498|47.49%|dense_f64|
|512|16.830/29.868|43.65%|15.487/28.282|45.24%|direct|

Это новые detached latency, same protocol mean of case medians, не реальная physical tick latency. Абсолютное время изменилось из-за runtime/load differences; сравнение только внутри corrected rerun. Все10 panels снова FIT выбрали gate_dense. Independent local panels reduction29.76–37.23% vs strong fixed. Exact gate8 800/8 800 на втором, 3 600/3 600 HELD первого. Численный выигрыш сохраняется после устранения confound: причина — genuine zero support, а не неудачный dtype. Prefix timing после исправления не универсален, D512 independent prefix26.39µs vs fresh float64 dense40.217 / fresh gate33.42; компактные случаи иногда проигрывают.

Corrected receipts physical_event_evidence_corrected_13411.json.xz, physical_event_evidence_corrected_13417.json.xz, physical_event_evidence_policy_corrected.json.xz. Воспроизведение: те же --minimal команды с дополнительным --corrected; затем --compare двух corrected receipts (mix legacy/corrected rejected). 6/6 unit tests включая exact dtype стабилизацию и silent regression. Старые предварительные receipts остаются как диагностика. Последующий **новый physical sidecar** эксперимент с dtype-stable baseline описан в NATIVE_EVENT_SIDECAR_REPORT.md, его actual ticks считаются отдельно.
