# A03 · Положительная калибровка спектральной массы

A02 обучал спектр, но плотное пространство теряло локальность. Здесь
C_j(x)=√w_j(cos ω_j x,sin ω_j x); Σw=1 на каждом 32-plane band,
w>0. FIT-only projected accelerated gradient на simplex с минимумом
.005 для пяти pure anchors и .0001 для остальных. Оптимизируется
сходство наблюдённых пар плюс штраф к равномерной массе. CAL выбирает
ridge из фиксированного набора или возвращает uniform. HELD отсутствует
в интерфейсе обучения. Префикс 64D при 256D сохранён побитово, поскольку
каждая полоса обучается независимо. Изменение весов — **другая версия
геометрии**, не скрытая модификация существующего source C.

12 новых независимых seed 7301..7312, 256 FIT,128 CAL,512 HELD;
та же authored stationary metric family, новый спектр и шум. 64D:
| layout | uniform RMSE | weighted RMSE | wins | protected mass before → after |
|---|---:|---:|---:|---:|
|local|.39751|.19191|12/12|.6875→.6684|
|mixed|.25584|.13014|12/12|.4375→.3210|
|dense|.12853|.10424|12/12|.1250→.1673|

Local становится лучше исходного dense не на всех метриках: сохраняет
больше независимого пространства, но хуже joint kernel. Mixed — полезный
компромисс, хотя масса protected region падает. Нужен следующий контроль,
который защищает не только неизменность координат, но и массу.
Дрейф контекста: RMSE .21168/.16370/.14742, не решён. Никакой semantic или
native вывод. Сильный raw law контроль A02 остаётся обязательным.

Одинаковые 64D point payload (256 B при FP32), спектр 1280 B FP64,
дополнительные 256 B веса FP64 на chart (не равная полная память с
uniform implicit). Фактические расчёты FP64; размеры FP32 — проектная
оценка, не измерение native. Нужен отдельный контроль полной памяти,
квантование и сохранение нижней границы.
Тесты: 2/2 A03, exact nested prefix, inverse/topology из A01,
аналитический lower chord не нарушен, точные protected координаты.

Reproduce:
```sh
OPENBLAS_NUM_THREADS=1 python -m pytest -q experiments/knowledge_core_unification/orange_spatial_atlas/test_weighted_spectrum.py
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_weighted_spectrum
```
