# M124 — физическая область из пар измерений, без action label в FIT
WISDM: два реальных разнесённых по времени окна одного recording
образуют self-supervised positive pair. Source marker применяется
только для устранения nuisance средних при FIT и mismatched-pair
контроля (не распознаём человека и marker не передаётся на inference).
Регуляризованная whitened симметричная cross-covariance выделяет
стабильные направления. Независимый CAL выбирает размерность/число
кластеров по избытку paired mutual information над mismatched
контролем, с поддержкой кластеров и complexity penalty.
HELD action annotations **только аудит после freeze**.

3 независимых разбиения, FIT16/CAL11/HELD16 participants,
288 paired HELD recordings на панель. Средние:
| view/method | held pair ARI | excess MI | action ARI audit | exact pair |
|---|---:|---:|---:|---:|
|signature PCA|.472|1.151|.266|.726|
|signature paired|.616|1.247|.214|.799|
|signature within-source paired|.616|1.150|.185|.809|
|signature shuffled-pair control|.328|.228|.030|.699|
|temporal PCA|.491|.962|.115|.697|
|temporal paired|.513|.508|.057|.774|
|temporal within-source paired|.458|.446|.056|.767|
|temporal shuffled-pair control|.126|.036|.005|.815|

Signature paired selects 8–12 stable clusters with 4D geometry,
improves paired physical stability and exceeds shuffled control,
but **action agreement remains weak and decreases vs PCA**.
The high exact-pair fraction of temporal sham is a collapse into
few clusters; ARI/excess MI exposes it. Thus we learn physically
stable domains without explicit activity-label fit, NOT all 18
semantic categories. Next M125 authored observed cue cooccurrence
grounding with source- and phrase-disjoint CAL/HELD, not natural speech.
Related: [SFA](https://doi.org/10.1162/089976602317318938),
[Barlow Twins](https://proceedings.mlr.press/v139/zbontar21a.html),
[IIC](https://arxiv.org/abs/1807.06653).
`M124_PAIRED_DISCOVERY_RESULTS.json`; [WISDM](https://doi.org/10.24432/C5HK59).
