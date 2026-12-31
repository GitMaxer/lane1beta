# M105 — M103 изометрия и hard guard в настоящем прогретом Flat

Два независимых Flat2×128, 256/512D, одинаковый native teacher
по реальным HAPT источникам, локальная измеренная branch voltage
для обучения. Все 64D cue unchanged, все extra synapse slots те же,
36 эпох A и B. 4+4 первых допущенных held rows на организм,
16 нативных ticks на оценку. 128 warm, 2304 evaluation cortical
ticks, 11308 local branch ticks; exact runtime rollback.
Не inference через Mesh, speech/logits не изменялись.

| seed | arm | null new | new local V before→after | new spike Hamming before→after | held old parity |
|---|---|---:|---:|---:|---:|
| 86101 | raw | .011 | .1078→.1059 | .000366→.000366 | 4/4 |
| 86101 | chart | .656 | 1.0929→.1607 | .002075→.001099 | 4/4 |
| 86101 | goal | .699 | .7306→.1387 | .001221→.000610 | 4/4 |
| 86111 | raw | .050 | .0303→.0294 | 0→0 | 4/4 |
| 86111 | chart | .874 | .2259→.0650 | 0→0 | 4/4 |
| 86111 | goal | .905 | .2718→.0274 | .000244→0 | 4/4 |

Global permutation matched physical comparison in JSON; exact old
spike and Mesh held parity 8/8 for every arm. Contextual isometry
делает физически доступную пластичность намного больше, а новый
контекст обучаемым при old protection. Но raw уже имеет сильный
zero-shot transfer, особенно seed86101, и остаётся лучше по абсолютной
new spike Hamming после B. Это удачный механизм capacity/retention,
не доказанное универсальное преимущество. Уточнение M109: защищать
весь chart span, а не только ограниченные TRAIN rows.
`M105_NATIVE_CONTEXT_PLASTICITY_RESULTS.json`; [HAPT](https://doi.org/10.24432/C54G7M).
