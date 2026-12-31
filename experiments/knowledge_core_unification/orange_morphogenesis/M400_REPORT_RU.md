# M400 — выбор эффективного ранга переходной геометрии, а не только topology

M398–M399 заранее предполагали полный направленный 3-state graph. Здесь сравниваем 60 rank-2 closed-cycle spaces с 15 rank-3 inverse-only matchings (три независимых обратных пары, без ограничения треугольного цикла). Rank3 не определяет однозначно число или топологию физических узлов: разные деревья дают один и тот же inverse-only subspace. По-прежнему ограниченный класс шести opaque действий, не arbitrary graph discovery.

Raw normalized energy score (fraction-r/6)/(1-r/6) ошибочно выбирал rank3 для большинства HAPT. Вместо этого используем FIT-only Gaussian density approximation: per-channel S=XᵀX/n, i=tr(P S), o=tr(S)-i; τ=tr(S)/6, λin=max(i/r,.03τ), λout=max(o/(6-r),.03τ); если λin<λout, isotropic τ. Специально нулевая энергия даёт нулевой выигрыш. Covariance λout I+(λin-λout)P. Log likelihood относительно isotropic:
`-.5[r log(λin/τ)+(6-r) log(λout/τ)+i/λin+o/λout-tr(S)/τ]`.
Здесь raw second moment per profile, не центрированная conventional PCA; концептуально связан с [Probabilistic PCA, Tipping & Bishop](https://doi.org/10.1111/1467-9868.00196) и [Automatic Choice of Dimensionality](https://proceedings.neurips.cc/paper/2000/hash/7503cfacd12053d309b6bed5c89de212-Abstract.html), но это новая ограниченная projection-family approximation, не их Bayesian алгоритм.

CAL не подгоняет ни одну variance: оцениваются все 75 заранее FIT-моделей, требуется совпадение уникального winner, положительная log gain и p<=.05 на max-statistic с 255 within-participant CAL permutations. Условно на FIT это global exchangeability null, не вероятность истинности rank. HELD только независимая оценка. Все модели и CAL test pin source-bound, отзыв одного источника блокирует receipt.

24 новых реальных HAPT split seeds (после отдельно exploratory 24; участники повторяются между split, группы 13 FIT/9 CAL/7 HELD disjoint внутри). Действия произвольно перенумерованы; endpoint annotations только эталон benchmark:
- FIT rank2 + oracle signed topology 24/24; energy-normalized comparator 1/24.
- Фиксированный FIT likelihood на CAL rank2 23/24; same winner и все admission 19/24, все 19/19 correct. HELD rank2 24/24, exact topology 16/24 (не универсальная устойчивость). Все CAL p=1/256; 0/24 shuffled controls прошли.
- Отдельные **synthetic** контроли: 12 rank2 генераторов + 12 rank3 независимых inverse matchings, Gaussian noise .08; 24/24 FIT, CAL, HELD rank/topology и квалификация exact. Значит механизм не предопределён выбирать rank2. Это численный контроль, не новые реальные состояния.
- Все 19/19 real +24/24 synthetic receipts блокировались при отзыве. 3/3 tests: projector idempotence/rank, score parity с прямой Gaussian logpdf, обе families и нулевой/overlap control.

Приобретение структуры в ограниченном наборе гипотез из физических наблюдений; не native semantics, не доказательство языка и не самостоятельное определение произвольного числа состояний.
