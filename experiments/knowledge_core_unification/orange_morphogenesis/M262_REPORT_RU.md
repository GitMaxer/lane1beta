# M262 — richer HKB geometry from multiple source windows without actor vote inflation

M252 deliberately used one actual observation per actor (~37 FIT actors). It discarded independent time windows of the same actor. M262 keeps same FIT/CAL/HELD actor partitions, allows one/two/four real recorded windows per source group, each group total weight1, no group crosses FIT/CAL. Every numerical vector extracted directly from active canonical HKB packet values. Weighted ridge and residual SVD, CAL chooses rank/regularization by actor-balanced metric. The model remains inferred M; repeated samples do not become independent factual witnesses. 6 overlapping participant partitions, 1137 actual registered packets, 3223 held windows (13 distinct held actor groups/panel, overlapping panels, not 3223 independent people). Held includes all available verified windows of these excluded actors.

| per actor windows | Mean held actor-balanced MSE | Mean per window MSE | harmed windows total |
|---|---:|---:|---:|
| Prior |.163431|.138585|0|
| 1 |.091637|.082770|612|
| 2 |.068579|.062588|421|
| 4 |.054613|.051237|434|
| 4, one FIT window revoked, rebuilt |.054763|.051387|434|

Four observations per actor vs one: **40.4% lower group-balanced MSE**, 6/6 panels; vs two20.4%, 6/6, vs prior66.6%. Four-window geometry has full rank47, all panels, not evidence for arbitrary compression. Correction norm² increases 3.84→6.13; need magnitude coding/physical tests rather than treating numeric accuracy as physiological benefit. More observational data, not same-budget superiority; group balancing policy still needs equal-budget comparison with row weighting under imbalanced coverage. 151481/151481 deterministic reordered receipt coordinate comparisons,12/12 stale/retired refusals, one-window removal preserves number of independent FIT groups in6/6. One focused test group separation, exact deterministic receipt order, duplicate source rejection. [KIT](https://doi.org/10.1089/big.2016.0028).
