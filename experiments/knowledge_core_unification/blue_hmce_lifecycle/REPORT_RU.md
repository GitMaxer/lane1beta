# L1 — жизненный цикл мостов при меняющейся контекстной геометрии
Отдельная **detached synthetic** задача, не native SLL: наблюдаемые пары 64D с блоками 20/14/10/8/12 (точный неизменный identity output), два известные контекстные маршрута, 10 последовательных эпох×3 новых seed, independent source groups fit/cal/held. Один контекст сохраняет закон, другой меняет sparse bridge graph, есть независимый случайный невыучиваемый контроль. Два независимых calibration окна для admission/retirement. Все сравнения имеют одинаковую 432-коэффициентную верхнюю границу дополнительных bridge/residual весов (full dense — отдельно более дорогой oracle), не обязательно одинаковый фактический размер. Matched norm sham имеет точные те же edges, count, Frobenius norm; коэффициенты перемешаны. Все маршруты используют предоставленный synthetic context; это не inference ролей в организме.

| Comparator | Mean held RMSE | after ctx1 change | inactive chart held RMSE | mean extra coeffs | proper/false edge slots | qualified epochs /30 |
|---|---:|---:|---:|---:|---:|---:|
|local|.5267|—|—|0|0/0|0|
|static sparse|.2034|.58843|.17496|244|42/18|21|
|adaptive|.1895|.22240|.03841|206.4|42/6|21|
|norm sham|.6503|.68225|.69364|206.4|42/6|0|
|dense low rank|.3552|.38547|.35204|432|—|0|
|dense full|.0551|.05548|.05524|2816|—|30|

Adaptive admits first correct graph on second independent window on all3 seeds, retires obsolete routes and acquires all new edges on second changed-context window. Recovery .038 after delay; stable context chart held unchanged in unrelated epochs. False edge slots retained for one hysteresis window only. Static is better on early stable context (.03865 vs adaptive .13335 because adaptive 2-window admission delay), whereas adaptive improves changed context and inactive context history. Dense full best mean error, but >6× upper bridge budget; not infer sparse universally better than dense. In random-world control, no bridge admitted; 0/30 route qualifications (RMSE ceiling .15) for every variant. No identity output mutations, explicit unknown context refuses. 4/4 deterministic tests, source-disjoint groups; calibration threshold predeclared prior to JSON result. One serialization defect (numpy int64) fixed before result, no hypothesis/threshold change. Actual CPU wall proxy stored per epoch, not energy. No native cycles included.

Next: connect this logic to typed observation authority: do not infer bridge from source ID; require repeated group-independent observed relation, quarantine revisions and unknown charts, retire no-longer-supported contacts. Integrate with engineering candidate only after compatible bridge snapshot and independent controls; keep stronger dense option for dense laws. 
