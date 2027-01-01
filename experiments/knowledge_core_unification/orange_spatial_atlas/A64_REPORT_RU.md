# A64 — физическое подтверждение хронологических роторов на независимом WISDM

Источник [WISDM UCI, Weiss 2019](https://doi.org/10.24432/C5HK59) CC BY4, fixed archive SHA из A54. Парные actual same-device gyro и accelerometer timestamps. Предзаданный quasi-static endpoint proxy: ±0.25s вокруг timestamp, ≥8 samples, coverage both sides, norm средней acceleration 8.5–11.1 m/s², RMS variation≤.9 m/s². Первый eligible contiguous 128- или 64-increment interval per subject/device/activity, actual dt .02–.12 sec, observed angular dose≥.2. Не выбирались интервалы по ошибке модели. 1208/1836 допустимых windows (628 skipped), 51 участник, phone679/watch529, 86 144/66 688 actual gyro increments. Это **частичный gravity direction proxy**, yaw не наблюдаем, возможна residual linear acceleration; не истинная полная ориентация.

6 participant-disjoint FIT/HELD resplits, отдельно device, FIT выбирает sign и left/right multiplication, HELD оценивает. Все 12 fit выбрали одинаковое convention −1/left. Equal-dose reverse, shuffled chronology, commuting sum, identity:
|device|order mean chord error|identity|reverse|sum|shuffle|
|---|---:|---:|---:|---:|---:|
|phone|.0510|.1635|.1347|.0956|.0988|
|watch|.0446|.3120|.2513|.1579|.1617|

Phone chronological −46.6% vs commuting sum, watch −71.8%; wins vs sum 1351/2119 and 1278/1625 held split observations (повторные разбиения одной популяции; не независимые корпуса). В отличие от A54–56, здесь сравнение с отдельно измеренным accelerometer proxy, не только численным integral. Но это наблюдаемое transport law, **не прогноз, не свободная семантика**, не доказательство всей Clifford algebra. No native. Дальнейшее улучшение — local calibration of gyro bias/scale на FIT и external device transfer, без изменения измеренных source witnesses.
