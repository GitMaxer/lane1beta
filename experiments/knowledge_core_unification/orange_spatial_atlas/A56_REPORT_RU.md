# A56 — оптимальная сегментация реального измеренного пути в локальных роторах

Продолжение A54 на тех же 1815 корректных WISDM windows, 51 участник, 128 actual measured gyro increments/window. Численный эталон — chronological SO(3) product с действительными timestamp; не независимая истинная ориентация и не forecast. Для каждой пары дискретных границ a,b берётся кратчайшая geodesic между измеренными endpoints, а вклад (E(a,b)=\sum_{a<t<b} d_{SO(3)}(Q_t,\operatorname{SLERP}(Q_a,Q_b,(t-a)/(b-a)))^2). DP по сумме вкладов находит глобальный минимум **в этом дискретном классе** для заданного числа segments. Exact pi convention сверена с локальной SciPy rotation; 2 regression tests incl brute-force enumeration, независимая SciPy cost parity на 59 реальных windows ×4 segments, FP32 wire roundtrip, одинаковые payload и независимые controls. Сравнение ≤1e-6 rad с min uniform/greedy прошло 1815×4=7260 случаев.

|segments|uniform A54|greedy A54|optimal A56 mean path RMSE|optimal p90|payload B|
|---:|---:|---:|---:|---:|---:|
|2|.4044|.4259|.3209|.7047|36|
|4|.2888|.2574|.1947|.4656|72|
|8|.1970|.1506|.1152|.2942|144|
|16|.1088|.0720|.05861|.15063|288|
|24|—|—|.03722|.09855|432|
|32|—|—|.02645|.06908|576|

Путь с max geodesic deviation ≤.35 rad, RMSE≤.15 и endpoint error≤1e-5 квалифицируется только после независимой проверки **фактического FP32 wire**. Отдельная constrained DP запрещает segment max>.35, затем выбирает минимальное допустимое число segments до 32. Получено **1802/1815 qualified**, 13 отказов; qualified median72 B, mean119.25 B, max576 B vs 1536 B raw gyro increments без timestamps (служебная source/epoch/chart metadata отдельно). Ограниченный DP оптимален по squared error для фиксированного max bound при double precision; округление wire проверяется, поэтому это не претензия на оптимальность по всем FP32 коду или между sample index. Сохраняет наблюдаемую геометрию в данных sample points, не гарантирует истинность, future или неизвестный промежуточный путь. 
