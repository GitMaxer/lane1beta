# A63 — непрерывное время в локальной rotor wire

A56 оптимизировал геодезические сегменты по дискретному sample index. Теперь DP использует дробное **реальное время** из WISDM timestamps; independent wire хранит общий FP32 duration, uint16 count и 18B сегмент (uint16 normalized endpoint + FP32 quaternion). Запрос (u∈[0,1]) может иметь произвольную временную отметку: decoder не нуждается в исходной сетке samples. Wire exact parse/roundtrip, strict monotonic time endpoints, finite quaternion, actual FP32 values. Это кандидат continuous trajectory через записанные точки, не ground-truth между ними и не прогноз; source/time authority отдельно.

Те же 1815 actual WISDM trajectories, одинаковые sample count и источник. Sample-index reference A56 vs actual-time DP and quantized wire mean observed RMSE rad:
|segments|A56|timed A63|timed better /1815|timed B|
|---:|---:|---:|---:|---:|
|8|.1152083|.1152048|873|150|
|16|.0586115|.0586071|899|294|
|32|.0264522|.0264487|939|582|

Не значимый универсальный numerical gain (WISDM cadence почти регулярная); даже top-decile irregularity mean CV .033 — преимущество небольшое. Но теперь наблюдатель может independently query continuous t без raw sampled timestamps (time normalization/duration header). Same explicit source-observed gate RMS≤.15 rad, max≤.35, endpoint≤1e-5, ≤32 segments after FP32/uint16 wire verification: 1802/1815 accepted, 13 refused, median78B mean125.25B, 6B больше A56 (самостоятельное время и count). Exact cost parity and invalid wire tests; unchanged sample-index path remains supported. No native.
