# M127 — нелинейное self-supervised paired clustering
IIC-style mutual information по двум реальным разнесенным физическим
окнам. Сравнение plain IIC, positive pair + same-source mismatched
negative MI penalty, shuffled positive control. Ни action labels, ни
participant identity не входят в признаки/inference. Независимый
CAL выбирает K по excess paired MI. Held action labels только аудит.

3 WISDM панели, 288 HELD pairs each. Средние:
| arm | K | physical pair ARI | pair exact | excess MI | action ARI |
|---|---|---:|---:|---:|---:|
|plain|4,4,12 (8 active)|.698|.836|.811|.155|
|contrast|4,4,4|.780|.888|.707|.123|
|sham|4,8,8|.506|.745|.875|.181|

Contrast действительно стабилизирует paired domains (ARI .780 vs
linear paired .616), но делает только 4 грубых области, semantic
action agreement хуже M124 PCA .266 и даже sham .181. Высокая
excess MI у sham показывает недостаточность этого критерия для
семантического открытия. Не утверждаем автономное распознавание
действий. Нужен causal/interaction context и source-observed
семантическая связь, а не только invariant clustering.
`M127_PAIRED_IIC_RESULTS.json`; [IIC](https://arxiv.org/abs/1807.06653),
[WISDM](https://doi.org/10.24432/C5HK59).
