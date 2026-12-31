# M254 — независимая проверка CAL-only sparse abstention и равной дозы

3 новые Flat2×128 254101/111/121, 8 CAL +8 HELD на organism, 24 held; fixed cue, Θ and exact native reference. CAL gate only from predicted top4 norm, threshold chosen in CAL; requires at least2 teacher-active and2 teacher-null actors per panel. Actual CAL activity 8/8,7/8,8/8: **0/3 qualified gates**, no selection based on held; adaptive==always sparse. Held22 teacher-active and2 null.

| Mode | branch MSE | Mesh MSE | Spike hamming | measured L2² dose |
|---|---:|---:|---:|---:|
| Top4 |5.04517|.00101620|.0059611|.481386|
| Full14 |5.05688|.00100771|.0065002|.598444|
| Full14 same norm |4.89804|.00100624|.0065002|.481564|
| Random4 same norm |6.87827|.00096581|.0060425|.481823|
| Source-mispaired4 same norm |8.23213|.00166886|.0092417|.481553|
| Zero |5.94224|.00079273|.0050761|0|

Top4 saves19.56% delivered L2² vs unscaled full14; at matched delivered dose difference <.1%, dense full14 actually lower branch MSE, sparse slightly lower spike error. True source correspondence matters for branch vs matched random/mispair; zero still lower Mesh/spike. In teacher-active cases sparse branch5.272 vs zero6.249, but spike .006492 vs zero .005538. Teacher-null: sparse incorrectly changes spikes1/2, full/random/mispair 2/2; zero exact. Do not qualify a new gate: native CAL coverage too sparse to learn abstention. More source actor coverage or uncertainty mechanism not conditioned on actual future teacher at runtime. No claimed device energy or language performance. [KIT](https://doi.org/10.1089/big.2016.0028).
