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
