# A05 · Целочисленная балансировка спектральных весов

В A04 simple largest remainder отказал почти всем local/mixed при точных
массовых ограничениях. Здесь выбираем floor/ceil для каждой координаты
через binary MILP: сумма 65536, целочисленная нижняя граница anchors и
каждой защищённой группы, минимум L1 rounding error. Независимый exact
integer verifier остаётся обязательным; timeout/неосуществимость = refusal.

12 повторных seed A04 и 12 новых seed 7501..7512; тот же 64D payload,
64 B weights, CAL-only selection. 72 layout/world panels.

| cohort/layout | A04 pack RMSE | A05 pack RMSE | float guard RMSE | A05 uniform fallback |
|---|---:|---:|---:|---:|
|paired local|.38028|.28958|.22927|4/12|
|paired mixed|.22722|.15472|.15471|0/12|
|paired dense|.10416|.10401|.10401|0/12|
|fresh local|.39189|.26585|.23121|2/12|
|fresh mixed|.24906|.15762|.15761|0/12|
|fresh dense|.10797|.10119|.10119|0/12|

Все 144 packed panels (prior+balanced) проверены точными целочисленными
guard. Balanced существенно улучшил mixed (не использовались HELD для
выбора), 24/24 mixed без uniform fallback, но local по-прежнему иногда
неосуществим при floor/ceil. Следующий шаг — небольшая ограниченная
целочисленная коррекция вместо floor/ceil-only, без потери guard.
4/4 focused A04+A05 tests. Не утверждаем улучшение runtime, native или
общей семантической памяти.
