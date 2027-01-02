# A18 — адаптивная численная точность после фактического T4 результата

A12 показал зависимость победителя от железа при очень малом отрыве. Можно ли использовать FP32 для большинства запросов, а вычислять FP64 только там, где арифметика не гарантирует выбор?

**Условная математическая гарантия.** Пусть `u` — unit roundoff, `gamma(n) = n*u/(1-n*u)`. Для нормальных конечных чисел FP32 с обычным rounding и полноценным накоплением, conservative projection error `EP = gamma(2d+4)*abs(X)@abs(U)` (включает преобразование FP64 inputs, произведения и сложение). Для `p,q` rounded projections и ошибок EP,EQ:
`E = EP*(abs(q)+EQ)+abs(p)*EQ+gamma(2r+4)*abs(p)*abs(q)`, суммирование по r.
Обычный matrix reader использует row-uniform bound на все candidate scores (max по ключам), чтобы не строить вторую плотную FP64 score matrix. Если max lower выше всех прочих upper, ответ квалифицирован. Иначе сохраняем все потенциально победившие кандидаты, вычисляем FP64 только на этой группе, снова проверяем интервалы. Равные scores не объявляем уникальным решением. Это conditional model, а не universal GPU certificate; no FTZ/TF32/underflow/overflow assumption. FP64 oracle — числовой reference.

36 свежих matched panels, seed1811/1817/1823, d64/256/512, rank2/8, 32×128 или 256×2048. Две задачи: 5 184 естественных запросов + 5 184 пар близких кандидатов с заданными gaps. Exact ties не должны пройти.

| Метрика | Natural | Near-tie |
|---|---:|---:|
| Raw FP32 ошибки (уникальные) |0|882|
| Уже доказано FP32 |5036|15|
| FP64 fallback rows |148|5169|
| FP64 fallback candidate scores / all |308/9 510 912|10 338/10 368|
| Итоговые уникальные сертификаты |5184|4302|
| Full FP64 с тем же консервативным proof |5184|4302|
| Exact ties (отказ) |0|882|
| Wrong, measured bound violations |0,0|0,0|

Natural 97,15% запросов уже безопасны FP32, только 2,85% fallback; FP64 пересчёт кандидатов 0,00324% от полного score. Near-tie практически весь набор требует FP64. Весь fallback-группированный reader **медленнее** full FP64 proof в этом одном CPU microbenchmark: natural sum196,03ms vs113,78ms; near35,57 vs11,10ms. Это measured fixed-order timings включая создание интервалов и gate, а не только multiplication; количество пересчитанных candidate scores не эквивалентно времени, не стоит объявлять speedup. Причина — стоимость вычисления/сканирования границ и малый rank. Сохранить conditional precision safety как opt-in и использовать только при реально дешёвом bound или аппаратном FP64 bottleneck после измерения. Для данного CPU лучше strong full FP64, если precision обязательна. Не переносить произвольный empirical 1e-6 threshold в native.

3/3 tests PASS, local NumPy CPU. No GPU rerun, no native generation. A12 отдельно фактический Tesla T4.
