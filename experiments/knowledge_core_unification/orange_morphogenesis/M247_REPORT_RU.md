# M247 — разреженное физическое чтение M на реальном организме

Три independent Flat2×128 (217101/111/121), по 4 held actor-distinct физические окна, отобранные без оценки будущего. Та же source-learned reliability chart M225, 14 направлений и isometric 256D block sender, одна Θ, один BPE cue, общий 16tick zero-field prefix, actual 32tick response. Full14, dynamic top4, фиксированные2, top4 с перенормировкой до мощности full14, случайные4 и equal-power source-mispaired4; zero и независимый offline teacher из реально измеренного будущего. Физическая continuity и 12/12 replay exact, 4752 реальных ticks +192 warm. Доза — *фактически переданная* сумма квадратов rich input по native cue/локальным колонкам, не энергия устройства.

| Mode | 47D numeric MSE | Native branch MSE | Mesh MSE | Spike hamming | Delivered L2² |
|---|---:|---:|---:|---:|---:|
| Full14 |.54025|4.65294|.00152725|.00506592|.64998|
| Sparse top4 |.52383|4.35536|.00151850|.00503540|.54061|
| Fixed2 |.50722|3.97715|.00199046|.00663249|.32938|
| Equal-power top4 |.53110|4.51798|.00152666|.00507609|.64998|
| Random4 |.58654|5.60621|.00106961|.00384521|.22773|
| Source-mispaired4 |.71275|8.14546|.00204777|.00695801|.54047|
| Zero |.60096|6.07090|.00104463|.00366211|0|

**Top4:** native branch MSE −6,4% относительно full14, улучшение 3/3 organism panels, фактическая rich input L2² −16,8%; Mesh/spike почти равны full14 с незначительным улучшением. Unique source association matters: dose matched wrong-source branch 8.14546 vs4.35536. Fixed2 дополнительно снижает branch и dose, но **хуже** Mesh/spike, не рекомендуем. Random4/zero ещё лучше по Mesh/spike aggregate, поэтому не доказана универсальная семантическая или физиологическая польза. Top4 меняет real spikes от zero 8/12 (teacher9/12). Независимые более широкие панели и A/B adaptive gain нужны перед production. Это узкий перспективный кандидат сокращения active физического input при сохранении более точной ветвевой реакции, не ускорение whole organism и не измерение мощности GPU. [KIT source](https://doi.org/10.1089/big.2016.0028).
