# A04 · Сохранение нормы независимых областей

A03 научил веса, но при сохранённых координатах масса независимых областей
может уменьшиться. Ограничиваем для каждой из пяти осей и двух групп
(x,y) и (intensity,orientation) сумму w_j по незатронутым плоскостям
не меньше uniform. SLSQP решает convex quadratic на FIT, CAL выбирает
ridge или baseline, HELD не участвует. Для packed weights (32×uint16,
64 B вместо 256 B) largest remainder обязан дать целую сумму 65536,
минимальные anchor counts и точные целочисленные ограничения; иначе
отказ, не нарушение. Uniform fallback гарантирован.

12 новых seed 7401..7412, та же controlled stationary kernel family.
| 64D | free weighted HELD | retentive | packed | guards free / retentive / packed |
|---|---:|---:|---:|---:|
|local|.18850|.22927|.38028|0/12 / 12/12 / 12/12|
|mixed|.13282|.15471|.22722|0/12 / 12/12 / 12/12|
|dense|.10305|.10401|.10416|3/12 / 12/12 / 12/12|

У dense ограничение практически бесплатно (.00096 absolute RMSE).
Mixed сохраняет x-protected mass .4696 против .4375 baseline и .3061 free;
local .7005 против .6875 и .6306. Контроль защищает норму, не конкретное
поведение. Отрицательный результат: обычная целочисленная упаковка
практически уничтожает выигрыш local/mixed (12/12 и 10/12 uniform fallback).
Она не сохраняет saturating inequalities. Это не повод ослабить guard,
а основание следующего шага: точное constrained integer apportionment.

2/2 A04 tests. Код и данные в этом каталоге.
```sh
OPENBLAS_NUM_THREADS=1 python -m pytest -q experiments/knowledge_core_unification/orange_spatial_atlas/test_retentive_weights.py
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_retentive_weights
```
Отдельно: 64 B metadata экономит 192 B относительно FP64 weighted
weights, но uniform implicit имеет нулевой overhead; не whole-model
память/энергия. Синтетическая физическая метрика, не native/semantic.
