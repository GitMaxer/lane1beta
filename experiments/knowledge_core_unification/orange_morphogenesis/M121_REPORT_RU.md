# M121 — адаптивный output rank физической области по независимому CAL
Вместо хранения всех ridge output directions, SVD output alpha
на FIT; выбираем минимальный ранг, дающий ошибку независимого
physical CAL не более чем на 5% выше лучшей на заранее заданной
сетке ridge/rank. Mean retained, предсказанные deviations
проецируются; структурная FP64 защита + rounding residual
certificate. Не выбираем rank на held. WISDM 18 externally
witnessed domains, 4 панели 256/512D, 12 FIT/8 CAL/8 TRAIN/4 HELD
участников. 36864 физ. component ticks, 20160 local branch ticks.
Средний residual rank на chart 4.22–7.00. Все old domain trace
digests в каждом последовательном шаге exact (360/360 across
4×2 modes). 256D по-прежнему насыщается около wave2 (6 предыдущих
доменов); 512D lowrank raw 118111 имеет 33 free slots перед последней
волной, 118131 пять. Last wave update 266/84 nonzero weights;
new raw held V .921/.842. На 256D last wave новых writes 0,
V1.248/2.106. Whole-chart context binding хуже позднего raw:
last held new V21.721/6.294/15.689/9.492 против raw1.248/2.106/.921/.842
(соответствующие seeds); перенос общей физической геометрии критичен.
Это partial capacity improvement, не избавление от saturation.
Сравнение с полным структурным chart M120 ожидается, не
приписываем различие только lowrank до контроля. Следующий
перспективный шаг — shared physical atlas + private residual
binding и адаптивное расширение только когда capacity измеренно исчерпана.
`M121_LOWRANK_CAPACITY_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
