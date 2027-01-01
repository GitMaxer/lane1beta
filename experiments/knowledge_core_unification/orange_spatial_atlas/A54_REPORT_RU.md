# A54 — независимый реальный WISDM: адаптивная локальная геометрия пути

Новый внешний корпус [WISDM Smartphone and Smartwatch Activity and Biometrics Dataset](https://doi.org/10.24432/C5HK59) (Gary Weiss, 2019, CC BY 4.0), archive SHA 6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469. 51 участник, два разных реальных sensor devices, 18 activity intervals; из 1836 возможных отобрано 1815 корректных независимых source windows (21 нет допустимого непрерывного участка). По 128 actual measured gyro increments, dt из монотонных timestamp (20–120ms, не выдуманный постоянный интервал). Один первый валидный участок на subject/device/activity, без выбора по ошибке, не идентификация человека. Сравнение с точным хронологическим SO(3) product как числовым эталоном; **не независимый ground-truth pose**, не физическое предсказание. Интерполяция внутри блока по sample index; точные increments учитывают фактическое dt. Неполные rotations/path winding могут быть потеряны внутри сегмента, несмотря на точный endpoint orientation.

Локальные ротора с явными segment boundaries, адаптивный greedy split по максимальному наблюдаемому geodesic residual (в момент compression весь measured path известен). Сильные контроли uniform exact ordered segment products и uniform commuting summary (FP32, 3 rotation components). FP32 wire 4 rotor coords + uint16 endpoint = 18 B/segment, commuting 14 B. Заголовок/source/chart отдельно; полный raw 128×3 float32=1536 B плюс timestamps.

| segments | uniform path RMSE rad | adaptive | commuting | rotor/commuter numeric bytes |
|---:|---:|---:|---:|---:|
|2|.4044|.4259|.4821|36/28|
|4|.2888|.2574|.3915|72/56|
|8|.1970|.1506|.3034|144/112|
|16|.1088|.0720|.2014|288/224|

В 16 segments adaptive -33.8% mean path RMSE, mean max error .170 vs .339 rad (~50%), FP32 endpoint orientation error ~4.1e-8 rad (commuting .228 rad). 8 segments -23.5% path RMSE; 2 segments хуже uniform. 6 новых participant-disjoint resplits (25 CAL,26 HELD; одна и та же популяция): ни один бюджет 2/4/8/16 не достиг заданного 90% CAL coverage below .15 rad, все fallback 16 **не квалифицированы**. HELD fraction adaptive ~.844–.873 vs uniform .730–.774, commuting .633–.681. Поэтому не обещать tolerance на произвольном пути; расширить сегменты или честно refuse. Это evidence компактной адаптивной геометрии наблюдаемого пути, не доказательство превосходства над равноточными Euler/другими representation, не native runtime.
