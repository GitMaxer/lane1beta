# M25 — actual local physical credit: отрицательная квалификация
Base Wave16 6358798, Orange M24 664c252.
После числового M24 исследуем не прямое чтение MESH, а физическое обучение локальной дендритной связи. Actual native 64D input cue (action span given, name nuisance .25) проходит source-qualified learned M22 owner и 256/512D вектор, совместно с cue подаётся в DendriticTree. Зафиксированная отдельная native teacher колонка (другие дендритные веса, общий тип soma/mesh) получает **независимое наблюдение реального в данном симуляторе sensor delta**, а не class или answer ID. На TRAIN локальный teacher actual spike − dendritic sigmoid prediction передаётся в существующий DendriticTree.learn. На HELD обучение выключено; MESH получает только somatic spikes. Нет FEP/error передачи в output decoder, MESH weight mutation, full Flat runtime или speech.

Предрег режимы: bound, equal-source per-alias flat (mean from identical alias source groups), signed-permutation whole-Gram sham (same norm, cue angle, all pairwise relations), cue_only. 2 epochs, eta .005, amplitude12, gain.75, ticks16, native learner sees 12 aliases, held 12 unseen physical-learning aliases +12 unseen compositions, disjoint names. 8 panels (25111/256D,25119/512D, receiver25151/25169 × stock/centered); 41472 isolated physical ticks, max Gram error 1.33e−15. All 8×4×24 local training episodes update actual synapses; fixed sensory/mesh/gating weights verified.
Мотивация: [shunting/dendritic credit](https://arxiv.org/abs/2607.03556), [local dendritic balance](https://arxiv.org/abs/2010.12395), [Traces propagation](https://arxiv.org/abs/2509.13053). Not paper replication.

Mean per-panel held error before → after:
| mode | stock spike Hamming | stock Mesh MSE | centered spike Hamming | centered Mesh MSE |
|---|---:|---:|---:|---:|
| bound |.1064→.3019|.00463→.01710|.1217→.1040|.00650→.00543|
| sham |.1087→.3042|.00491→.01727|.1263→.0989|.00758→.00567|
| flat |.1064→.3028|.00464→.01713|.1215→.1048|.00649→.00548|
| cue only |.1053→.3220|.00436→.01771|.1163→.0927|.00676→.00616|

Stock all4 panels worsen in every arm; centered bound improves3/4, sham4/4; bound after beats sham Hamming1/4 centered,3/4 stock; Mesh 2/4 each. No specific semantic advantage; equal-info flat comparable. Spike count bound stock 255.74→186.41, simulated ATP .9910→.9943 (**not** device energy). Lack of calibrated unit alignment: scalar dendritic sigmoid currently compared with physical refractory event. This leads to a credible hypothesis, not proof: replace the locally supplied teaching error by time-local actual teacher/student spike difference. M26 independently tests causal low-pass event trace .8 vs FEP same budget. No default activation.
Physical test 1/1 PASS, including whole-Gram and frozen repeated Mesh exactness, malformed teaching trace refusal. JSON M25_LOCAL_DENDRITIC_RESULTS.json. Module benchmark_local_dendritic_intervention with --assets and --out.
