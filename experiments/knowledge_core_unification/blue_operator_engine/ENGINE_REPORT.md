# BLUE — компонуемое операторное ядро (промежуточный этап)

Baseline: `multidimensional-blue` 6bac45cd84adcdad6d9e2420f44b452a5c1ae3c2
содержит общий HMT14 1f7c2c91686a3701b5ee939dba569efe0181380a. HMT14
сохраняет независимые source snapshots, дозу/hazard и проверку native
локальности; 0 qualified skills. В HMT14 простой фиксированный single-pulse
(2,3) имеет те же 6/10 попаданий, что выборочный прогноз (хотя Brier лучше).
Поэтому для нового selector нужны независимые сильные fixed/static,
а не только слабый sham. [HMT14 report](https://github.com/GitMaxer/lane1beta/blob/1f7c2c91686a3701b5ee939dba569efe0181380a/experiments/multidimensional_knowledge/hmt14_predictive_horizon/REPORT_RU.md).

## Реализация

- `KnowledgeFrame`: 64 вещественных координаты, по умолчанию 24+24+16,
  независимые неизменяемые поля, identity связывает chart и FP64 bytes.
- `Phase`, `Bind`, `MultiBind`, `Program`, `OperatorBank`: типизированное,
  последовательное применение локального обратимого PhasePermutation и
  необратимых скетчей. Компиляция проверяет размеры/имена, запрет overwrite
  исходных полей; ошибка не маскируется результатом.
- `MultiBind` хеширует исходные поля по одному разу, затем выполняет
  общую циклическую свёртку. Это другой оператор, нежели chained
  pair sketch с повторным хешированием промежуточного результата.
- `ZonePage` и `resonate`: независимый нормированный gate выбирает
  подмножество страниц памяти; возвращается полная матрица резонансов.
  Никакой правильный ответ не входит в чтение. Ненулевые g не мутируют h.
- `PreparedResonator`: компилирует DAG из всех программ, но вычисляет
  лишь необходимые для выбранных страниц узлы. Общие префиксы исполняются
  один раз в пределах текущего source; никакого кэша содержимого между
  источниками. Мёртвые ветви не вычисляются. Учитываются hash terms,
  event products, phase channels, FFT bins (отдельно), dense fold,
  MAC чтения страниц и умножения g. Это операции модели, не джоули.
- `acquire`: на FIT по модулю нормированной комплексной корреляции
  оценивает неизвестную перестановку assignment, затем фазу. Считает
  разрыв до лучшей альтернативной перестановки (исключает каждое ребро
  лучшего решения); отдельный CAL должен подтвердить оператор. Дубликаты
  source между FIT/CAL отклоняются. Неизвестные/неподтверждённые операции
  не публикуются как знания; применение не получает целевой результат.

## CPU, detached

`benchmark_engine.py`: 4 независимых seed, 3 sparsity, 1/3/8 выбранных
страниц, 96 запросов на панель. Все 3456/3456 ответы общей/независимой
вычислительной схемы побитово одинаковы. На плотном h:
top3 event products 354650 vs 767437 (−53.8%), все8 370848 vs 2055552
(−82.0%). Median end-to-end software read 155 vs 249µs и 264 vs 614µs
соответственно. При 1 странице выигрыша нет. Это специально построенные
страницы с общими префиксами, не гарантия такой доли повторов в живом HKB.

`benchmark_prepared.py`: 4 других seed, 2304/2304 точных совпадений
значений и products; плотный h, backend dense, 1/3/8 страниц:
98.47→78.51 / 144.79→89.26 / 241.00→105.09µs с трассой. Без трассы
74.89 / 86.47 / 101.80µs. При ином выборе backend и архитектуре latency
не переносится автоматически. Учитывается 288 дополнительных bytes
скомпилированного массива на 12 комплексных каналов; Python metadata
и peak allocator не измерены.

`benchmark_learn_phase.py`: 8 seed, 4 размера FIT, 3 уровня шума,
2 класса законов; 192 независимых панелей. Для истинно мономиальной
геометрии при FIT8 и σ=.2 обе неизвестные перестановки квалифицированы
8/8; median relative held error на новых AB .0624 против .7977 у
неограниченной dense complex ridge. При FIT32 σ=0 — .0 vs .0117
(плотный сильный контроль также близок к истине, без учета штрафа ridge).
На плотном произвольном unitary законе все 96/96 попыток мономиального
кандидата отказались; **не универсальная модель**, необходим более
широкий класс операторов. При FIT4 σ=.5 только 3/8 квалифицируются,
median .2531 считается условно, отказанные случаи не выдаются за успех.
Истинный generator monomial именно из семейства кандидата. Известные
численные пары не равны самостоятельно приобретённому языковому знанию.

Reproduce from repository root with Python/NumPy/SciPy:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v \
 experiments.knowledge_core_unification.blue_operator_engine.test_engine \
 experiments.knowledge_core_unification.blue_operator_engine.test_prepared \
 experiments.knowledge_core_unification.blue_operator_engine.test_learn_phase
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_engine
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_prepared
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_learn_phase
```
JSON receipts published losslessly compressed (`xz -dk`).
No production enable; no native tick or energy claim in this report.
Native comparison is a separate stage.

## Дополнительная проверка: приобретение неизвестных операторов на реальных SDR

`benchmark_native_source_acquire.py`: 6 новых фактических Flat owners
(13337,13339,13367,13381,13397,13411), 1728 различных BPE ID,
source-disjoint FIT/CAL/HELD и владельцы с независимыми seed.
Из нативных HMT-проекций формируются C QR и Walsh (3 роли).
Закон перехода искусственный (мономиальный или плотный unitary), но
входы — реальные координаты VSA, не iid Gaussian. Clock не изменялся:
**0 native physical ticks** в этом тесте.

864 панели (6 owners×2 C layout×3 roles×2 laws×4 FIT sizes×3 noise).
Для мономиального закона с FIT8 даже σ=.15 квалифицировано 36/36,
median held composition error .0898 vs dense ridge .8477. FIT16,
σ=.15: 36/36, .0642 vs .5278; FIT32, σ=0: 36/36, ~0 vs .0037.
FIT4 σ=.15: лишь 24/36, .1457 условно на прошедших. Для произвольного
dense law 432/432 отказа, dense ridge .0038 при FIT32 σ=0; это ожидаемая
структурная граница. Никакого утверждения о семантической обучаемости.
Ошибка входного запуска (Path) и опечатка в имени noise исправлены до
успешного полного прогона; evidence только полное завершенное.
Reproduce:
```sh
PYTHONPATH=<torch-deps>:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
 python -m experiments.knowledge_core_unification.blue_operator_engine.benchmark_native_source_acquire \
 --assets <exact-gpt2-assets-directory>
```

## Реальный сильный backend и native-compatible page contract

См. `TENSOR_REPORT.md`: реальные C поля практически плотные.
На независимом native-SDR source audit 1727/1728 сильный no-cache backend
по ширине (dense32/64, direct256/512) совпал с fastest. Дополнительная
адаптация плотности в этой панели не нужна; event сохраняет точную
арифметику, но direct выигрывает latency на 256/512. 
`ZonePage(normalize_output=True, output_index=permutation)` теперь
опционально нормирует **после** точного переиндексирования, как native
Blue C; существующий default неизменен. Prepared direct без trace
использует `bind_fast`, отдельно считает support scans, sign/address
terms и diagnostic-only counts. Exact same output; trace mode extra
CountSketch diagnostics не скрываются в cost. 

Локальная `Unitary` инструкция добавлена к тому же typed bank;
`LocalUnitary` и последовательный `UnitaryPath` не требуют смены 64D
anchor. Reference/compiled parity и inverse проверены, complex products
и additions сохранены отдельными полями ledger. `Cost.counted` лишь
сумма разнородных термов для диагностического выбора, не одинаковая
стоимость FPGA/MAC, не показатель энергопотребления. См. UNITARY_REPORT.md
для доказательств, ограничений и ложноположительного cleanup при потере
AB/BA порядка.
