# GOA C04 — смешанная геометрия локального чтения над стабильным графом

**Основной результат:** форма метрики действительно важна, когда
в ограниченном числе координат надо сохранить разные типы отношений.
В synthetic hierarchy×cycle mixed geometry H×C превосходит сильный
факторизованный E×E при одинаковом объёме координат и FIT информации.
Но это выигрыш **приближённого ранжирования**, не нового доказуемого
факта. Typed graph/index остаётся точным и в испытанных маленьких
системах часто дешевле.

**Решение:** GO для дальнейшего исследования локального
типизированного оператора чтения (Poincaré для иерархии,
angular/circular для циклической зависимости). HOLD для
обязательного curved global HKB или утверждений о превосходстве
над текущим точным графовым чтением. Простая типизация операции
почти полностью определила выбор; отдельный сложный adaptive
metric selector пока не показал преимуществ.

## 1. Что сравнивалось

Ни реального HKB owner, ни native физики, ни source claims.
Детерминированные synthetic графы, случайная перестановка числовых node IDs;
иерархия, цикл, Cartesian hierarchy×cycle.

- **E**: евклидово расстояние.
- **H**: Poincaré ball `||x||<1`, кривизна -1,
  `d=acosh(1+2||x-y||²/((1-||x||²)(1-||y||²)))`.
- **S**: unit sphere, geodesic `acos(x·y)`.
- **C**: периодические angles, toroidal geodesic через wrapped
  difference (для ring обычно доминирует одна окружность).
- Mixed: одинаковая факторизация 3+3, E×E, H×H, S×S, C×C,
  H×C, обратная C×H. Контекстный scalar
  `d² = Σ share_i * d_i²`.
  Это явная weighted typed product-семантика, не автоматически
  кратчайший нетипизированный путь полного графа.

Все координаты хранятся обычными плоскими FP32 массивами.
Poincaré, spherical/circular и mixed **не требуют физически
искривлённого массива памяти**: геометрию определяют метрика,
ограничение координат и оператор преобразования. Это прямо
соответствует идее Dan о стабильном HKB и временной локальной
геометрии GOA.

### Matched fit information

В каждом факторе ВСЕ геометрии получают один observed graph,
одинаковые train/validation/held конечные pair-distance labels
(60/20/20), один weighted stress objective, одинаковый Adam
budget, два старта (общие spectral features или random).
Оптимизируется positive scale, не сама кривизна. Validation
выбирает restart; координаты quantized FP32 **до** validation
и held оценки. Poincaré optimizer projected Euclidean Adam,
не оптимальный Riemannian solver; вывод условен по реализации.

Cartesian quotient восстанавливается из components
противоположного типа ребра (не скрытых generator coordinates).
Проверяем точную уникальность каждой factor pair и
согласованность typed edges. Main graph-only condition не
использует отдельно предоставленные public category labels.

Храним ровно D=6 FP32 чисел на entity во всех matched
геометриях +16 bytes reserved scalar slots (scale+normalization
на фактор, unused для pure). Для mixed 3+3 повторённые factor
coordinates counted per entity; дополнительно показываем
реальную более компактную factor representation. Равный storage
между геометриями не означает одинаковый arithmetic runtime.

Endpoint evaluation: ровно 12 кандидатов на запрос, одинаковые
инвентари. Pure — пары HELD, никогда не в train/validation.
Mixed — хотя бы одна активная факторная пара обязательно HELD;
другие факторные компоненты могут быть известны из fit, это
как раз проверка композиции. Top5 = доля первых пяти
кандидатов, не хуже истинного пятого расстояния (ties accepted),
top1 = любой действительно ближайший. Это ranking graph-derived
distance, не семантический ответ или восстановленный факт.

Exact baseline: typed current adjacency BFS с фактическим
числом посещений, edge reads; quotient factor distance index;
предвычисленная точная int16 таблица расстояний. При наличии
самого observed графа exact current distance — 100% reference.

## 2. Независимые confirmation панели

Seed 2027010257, 3 FIT +6 HELD на семейство, 27 миров.
Pure n=63, mixed n=90 (15×6), 160 steps ×2 restarts/metric.
144 held endpoint query на семейство, 12 кандидатов,
1 728 кандидатных строк/family. FIT worlds фиксируют
global best geometry по validation distortion, не HELD:
C. Отдельно per-factor validation selector и простое
структурное правило H/tree, C/cycle.

### Top-5 ranking

| Модель | Hierarchy | Cycle | Mixed |
|---|---:|---:|---:|
| E / E×E | 96,81% | 100,00% | 89,86% |
| H / H×H | **99,58%** | 99,86% | 90,28% |
| S / S×S | 93,75% | 100,00% | 84,58% |
| C / C×C | 96,11% | **100,00%** | 94,03% |
| H×C topology | — | — | **98,61%** |
| C×H reverse | — | — | 86,81% |
| FIT-calibration selected | 99,58% | 100,00% | 97,92% |
| FIT-global C | 96,11% | 100,00% | 94,03% |
| Exact current graph | **100%** | **100%** | **100%** |

**Matched H vs E hierarchy:** +2,778 п.п., 6/6 миров,
world-bootstrap 95% CI [+1,944; +3,750].
**Matched H×C vs E×E mixed:** +8,750 п.п., 5/6 миров
(1 tie), CI [+4,444; +12,917].
H×C vs C×C +4,583 п.п., 6/6, CI [+3,056; +6,389].
Обратная ориентация C×H хуже: именно выбор метрики в
подходящей структурной области важен, не просто факт
наличия двух факторов.

Cycle: уже E и C дают одного и того же ближайшего в
top-5. **Кривизна не обязана улучшать ranking**, даже
когда точнее передаёт масштабы расстояния.

### Held distance distortion (normalized RMSE, меньше лучше)

| Фактор | E | H | S | C |
|---|---:|---:|---:|---:|
| Hierarchy | 0,11129 | **0,07451** | 0,14443 | 0,12007 |
| Cycle | 0,15157 | 0,16598 | 0,00231 | **0,00019** |
| Mixed tree factor | 0,15661 | **0,13756** | 0,34710 | 0,24177 |
| Mixed ring factor | 0,59782 | 0,64702 | 0,30865 | **0,01806** |

Малый ring factor (6 узлов, мало FIT pair labels) делает
подзадачу плохо обусловленной для некоторых моделей;
это ограничение протокола, не универсальный проигрыш
Евклида. Strong E×E получил те же данные/размерность/
инициализации/число steps, но не дополнительный
инвариант периодичности. Сравнение не доказывает
глобальный оптимум какого-либо embedding solver.

### Operator assignment evidence

- Hierarchy: validation выбрал H 6/6.
- Cycle: C 6/6.
- Mixed: H×C 5/6, C×C 1/6.
- Validation vs простой topology на mixed **−0,694 п.п.**
  (5 ties, 1 хуже), CI [−2,083; 0].
- Global FIT C слабее topology H в tree и H×C в mixed.

Поэтому тип структуры — уже мощная подсказка для GOA.
Обучаемый adaptive selector на validation пока не улучшает
простое структурное назначение H/tree, C/ring, и требует
попробовать несколько fit операторов. Это настоящая
отрицательная часть результата.

## 3. Сильные точные графовые baselines и стоимость

| Storage estimate, bytes per representative graph | Hierarchy 63 | Cycle 63 | Mixed 90 |
|---|---:|---:|---:|
| Equal-coordinate geometry budget | 1528 | 1528 | 2176 |
| Actual compact geometry estimate | 1520 | 1520 | 988 |
| Full undirected graph CSR | 752 | 760 | 1756 |
| Exact quotient CSR + mapping | 752 | 760 | **972** |
| Exact distance table + mapping | 7938 | 7938 | 1242 |

Raw lower-bound array storage (без Python объектов,
typed source metadata, directed evidence). Модели
хранятся в плоском FP32; adjacency uses int32,
точная таблица int16 при данном диапазоне.
В small mixed exact quotient **не дороже** compact
geometry по памяти: 972 vs 988 bytes. Для точной
таблицы 1242 bytes. Нет доказательства memory winner
при масштабном произвольном HKB; на структурированном
product графе графовая факторизация чрезвычайно эффективна.

За 144 query/family exact on-demand:
- hierarchy: 9072 visited nodes, 17856 edge reads,
  1728 requested lookup rows;
- cycle: 9072, 18144, 1728;
- mixed quotient: 2520, 4800, 2880.
Geometry selected: 1728/1728/2880 factor-score
evaluations соответственно. Операции различной природы,
не суммировать в искусственные work units.

Оптимизированный distance-only kernel не вычисляет training
gradient при inference. Exact formula parity 7/7 tests,
повторены все frozen main/scale панели; deterministic
digest совпал **точно** до/после оптимизации.

Сумма локального distance-read wall time (ранжирование
и FIT вне замера; 144 main queries):

| Operator | Hierarchy | Cycle | Mixed |
|---|---:|---:|---:|
| Exact on-demand BFS | 6,99 мс | 6,42 мс | 6,00 мс |
| Exact precomputed table | **1,92 мс** | **1,66 мс** | **2,68 мс** |
| Selected geometry distance-only | 4,59 мс | 3,06 мс | 6,68 мс |

Scale (72 query): BFS 5,24/5,51/3,02 мс;
exact tables 0,90/0,97/1,24 мс; geometry
2,16/1,43/2,72 мс. Геометрия может быть дешевле
полного BFS, но сильный точный table/quotient
при данном размере быстрее. Сравнение CPU компонентов,
не latency всего организма, не GPU или energy claim.
Стоимость подготовки таблицы/графа и fitting
сохранена отдельно.

Fit cost geometry отделён от чтения: на 6 held
мирах/family per geometry pair updates 2 248 320
hierarchy и cycle, 138 240 mixed factorized.
Per-world calibration selection требует четырёх
геометрий: 4×pair updates, а простой topology
может выбрать одну из известных. Стоимость setup
не бесплатна и должна амортизироваться.

## 4. Withheld actual edges: не путать rank с доказательством

Отдельный тест: ~10% actual directed typed edges
удалены; геометрии видят только оставшийся граф.
Для каждой скрытой связи predeclared candidate inventory
16 объектов (реальный target + 15 negatives, исключены
другие настоящие исходящие edges того же типа).
MRR/hit вычислены с ожидаемым рангом при exact ties.
Ground truth только evaluation; все withheld edges
в exact observed query **unknown**. Никаких inferred
facts не записываем.

Сильные graph ranking baselines: typed indegree deficit
(пропущенный parent/next), shortest path, personalized
PageRank, combined deficit+distance+PPR.
FIT worlds выбирают strongest global combined,
geometry link-fit глобально C. Все методы получают
тот же observed graph и кандидатов.

| HELD MRR | Hierarchy | Cycle | Mixed |
|---|---:|---:|---:|
| E | 0,3440 | 0,1833 | 0,4718 |
| H | 0,2997 | 0,1896 | 0,4619 |
| S | 0,1325 | 0,2104 | 0,4837 |
| C | 0,2847 | 0,1810 | 0,4106 |
| Graph combined (FIT-best) | 0,6786 | 0,7018 | **0,8254** |
| Graph typed deficit | **0,7220** | **0,7490** | 0,6892 |
| Shortest path | 0,0950 | 0,1439 | 0,3124 |
| PPR | 0,0950 | 0,1447 | 0,2652 |
| Random | 0,2402 | 0,3172 | 0,1884 |

36/36 hierarchy endpoints в разных компонентах,
36/36 cycle (удалённые ring links разрывают пути),
3/102 mixed. При disconnected tree/cycle геометрическая
ориентация между компонентами не определена наблюдениями;
никакой curved metric не создаёт недостающую связь.
Typed структурный deficit даёт существенно больше
полезного сигнала, но остаётся гипотезой.

### Отдельная помощь явной category metadata

Main graph-only quotient не квалифицируется при
удалённых mixed edges: 0/6 миров, поскольку разрыв
typed component портит эквивалентность factor IDs.
Это важное ограничение, не замена отсутствующих
связей геометрической догадкой.

В отдельном условии **явно предоставлены независимые
public categorical labels** `(tree-category, cyclic-category)`
со случайной нумерацией, не координаты или истинные
edges. Все factor методы и exact factor baseline
получают одни и те же labels; это дополнительная
информация, не сопоставимый победитель над label-free
graph-only задачей. Quotient выводится из оставшихся
observed edges при известной category equivalence.
Explicit product-structure hypothesis требует сохранить
неактивный фактор; ranking проверяется только на
candidate endpoint.

6/6 qualification при labels; mixed held MRR:
- public E×E 0,9011;
- public H×C 0,9216;
- public selected 0,9216;
- **public exact quotient 0,9559**.

Хорошо организованная типизация сама по себе
позволяет намного сильнее читать граф. Даже
здесь точный факторный index лучше геометрии.
Ни один missing product edge не превращён в
observed fact без отдельной source authority.

## 5. Shift структуры

На всех 18 HELD мирах два challenge:
1. Identity reassignment (20% swaps), degree/topology
   marginals сохранены; те же имена связаны с
   иным положением. Старый geometry source version
   уже не соответствует текущему.
2. Actual structural shift: tree leaf reparent,
   ring shortcuts/chords; для mixed изменены
   quotient graph edges и перестроен typed product.

36/36 stale geometry sources отклоняются настоящей
version check; stale ranking ниже — только diagnostic.
Новый graph refit использует тот же FIT budget.
Exact graph query всё время 100% by definition.

| Shift top5 | Hierarchy stale→refit | Cycle stale→refit | Mixed stale→refit |
|---|---|---|---|
| Identity reassignment | 78,61→99,72% | 80,83→100% | 83,61→97,92% |
| Structural edit | 91,39→99,86% | 67,08→96,67% | 93,47→93,75% |

Mixed structural: top1 87,5→86,81%, т.е.
refit не улучшил эту метрику. Не каждый новый
chart приносит gain. Даже когда stale ranking
случайно хорош, он не current source.

## 6. Fresh scale

Seed 2027010258, 2 FIT +3 HELD/family, pure n126,
mixed n248 (31×8), 120 steps ×2 restarts, D6 прежний,
72 endpoint query/family. Без новых revision runs;
это отдельная масштабированная replication, не
zero-shot.

| Top5 | Hierarchy | Cycle | Mixed |
|---|---:|---:|---:|
| E / E×E | 93,33% | 100% | 90,83% |
| H / H×H | **97,78%** | 100% | 90,00% |
| S / S×S | 92,22% | 100% | 83,61% |
| C / C×C | 95,28% | 100% | 90,28% |
| H×C | — | — | **96,11%** |
| C×H | — | — | 86,67% |
| Validation-selected | 97,78% | 100% | 96,11% |
| Exact current graph | 100% | 100% | 100% |

Hierarchy H−E +4,444 п.п. (3/3 positive);
mixed H×C−E×E +5,278 п.п. (3/3, CI [+0,833; +12,5]),
H×C−C×C +5,833 п.п. (3/3).
Validation H/tree, C/cycle, H×C mixed — 3/3 всех,
никакого выигрыша относительно простого type selector.
Held normalized RMSE cycle E .15019, C .00025,
но ranking опять одинаковый.

Withheld edges: 36/36 disconnected tree, 36/36
disconnected ring, 6/144 mixed. FIT global graph
combined MRR .6796/.7047/.9111; strongest
global geometry MRR ≤.3654/.2187/.7276.
Mixed graph-only quotient не квалифицирован;
public labels factor exact MRR .9913,
E×E .9826, H×C .9826, selected .9826.
При таком уровне структурной идентификации
дополнительная геометрия уже не даёт gains.

Mixed248 compact geometry 2468 bytes,
exact quotient CSR+mapping 2452, exact table+mapping
4034. Equal-coordinate budget5968 bytes.
Pure126 equal geometry3040, adjacency1508/1516,
APSP table31752. Отсюда sensible GOA может предпочесть
дешёвый exact quotient/index, а не навязывать
геометрию когда связи уже известны.

## 7. Практическое решение для GOA

1. **Оставлять authoritative HKB typed stable graph.**
   Геометрическое положение/близость — не fact
   и не evidence отсутствия связи.
2. **Flat storage + local metric operator.** H/C
   — это операторы математического чтения плоских
   координат. H×C существенно лучше E×E в
   matched synthetic cross-zone retrieval, но
   сложная постоянная global curved memory не нужна.
3. **Сначала дешёвый structural/typed index.** Когда
   quotient, known role или точный путь доступны,
   не платить за обязательную геометрию. Она полезна
   как approximate proposal/ranking в задачах
   без дешёвого точного оператора.
4. **Типизация и operator assignment.** Простое
   H/tree, C/ring сильнее/равно calibration selector
   в испытанных классах. Исследовать learned selection
   только в неоднородных локальных подграфах, где
   структура реально неоднозначна; cost-match
   с явным type heuristic.
5. **Versioned temporary geometry.** Любая ревизия
   graph identity/facts инвалидирует geometry source
   qualification. Не превращать stale proximity в
   новый факт. Повторный current chart только при
   необходимой полезности и бюджете.
6. **Ограничение fundamental knowledge**: withheld
   bridges не восстанавливаются геометрической
   догадкой; public stable category labels и
   typed topology дают более мощные constraints.
   Для новых фактов нужны независимые наблюдения
   (B04/B05), а не растяжение/искривление пространства.

Никаких native language/learning/energy assertions.
Данные synthetic, dimensions6 vs concept64/256/512,
простые graph families; дальнейшее масштабирование
на реальный HKB требует отдельных matched тестов.

## Воспроизведение

Python 3.10+ / NumPy, CPU.

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_curvature_lab.py
OPENBLAS_NUM_THREADS=1 python curvature_lab.py --out result.json
OPENBLAS_NUM_THREADS=1 python curvature_lab.py --seed 2027010258 \
  --fit-worlds 2 --held-worlds 3 --steps 120 --scale 2 --no-revision --out scale.json
python analyze_results.py
```

7/7 focused tests (distance gradient finite-difference,
distance-only exact formula, equal storage/projection,
typed quotient exact and held candidate pairs, source
revision refusal, withheld proof boundary/public labels,
product coordinate storage). Fresh frozen result digests:
- main `23e8c39c0907f4022c74b2dc16604cd51c5cbf1bf08144e74539be8a5da332cb`
- scale `1c193e08cc9efe86015726e7bc16284df04c65c808225f3e7d2380ed962fff75`

Protocol `PROTOCOL.md`, source/test, result/scale JSON,
world-level paired `analysis.json`, distance-only parity,
SHA256SUMS. No branch publication, no HKB write.
