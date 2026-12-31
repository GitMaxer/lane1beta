# M110 — защита всей текущей chart области в полном warm Flat
M109 проверял изолированный native tree→soma→Mesh. Здесь три
независимых warm Flat2×128, включая failure107101. Одинаковая
64D cue, native full cortical step, measured branch teacher.
Analytic vs empirical guard, seed/fit/eval predeclared.
192 warm +4992 full evaluation ticks, 21890 local branch ticks,
exact runtime/RNG rollback.

Все 3×3 analytic варианты имеют **12/12 old held spike + Mesh
trace** по каждому binding (36/36 совокупно). На проблемном
107101 empirical chart/goal уже сохранили 4/4 spikes, но потеряли
Mesh parity (3/4 и 2/4); whole-chart guard исправил 4/4 каждое.
Новая доступная доля null-space 0.423–0.715 chart и
0.463–0.751 goal против 0.005–0.018 raw. Однако strict analytic
guard снижает скорость/качество нового обучения: new held local
V MSE после B:
| seed | raw empirical / analytic | chart empirical / analytic | goal empirical / analytic |
|---|---:|---:|---:|
|86101|.1059/.1072|.1607/.2999|.1387/.2662|
|86111|.0294/.0298|.0650/.0769|.0274/.0341|
|107101|.1889/.1964|.2433/.4359|.2929/.4155|

Raw лучше по абсолютной local voltage в этом опыте. Поэтому
защита capacity ≠ доказанная универсальная полезность binding.
M113 constrained inverse solve призван улучшить этот компромисс;
M116 full Flat сравнение проводится отдельно.
`M110_NATIVE_CHART_SPAN_RESULTS.json`; [HAPT](https://doi.org/10.24432/C54G7M).
