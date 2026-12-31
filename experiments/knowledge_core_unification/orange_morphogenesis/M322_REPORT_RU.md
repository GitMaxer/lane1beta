# M322 — градуированное снятие тонического dendritic drive

Research-only wrapper existing `center_basal_drive`: β∈[0,1] вычитает долю штатного tonic term из реального branch drive до native soma integration. Unit β0 exact stock, β1 exact native centered, branch credit, membrane and plateau identical at endpoints. No changes to native package/decoder. CAL independent source groups выбирают β из окна 0,.125,.25,.375,.5,.75,1 по source-induced native events с cue-only spike budget 65–135%; no endpoint labels in calibration. HELD 9 groups×2 words,3 fresh Flat,8784 physical ticks +192 warm,36/36 exact replay. Selected β=.125/.5/.5.

| Arm | Stock spike endpoint /9 | Adapted /9 | Stock Mesh /9 | Adapted Mesh /9 |
|---|---:|---:|---:|---:|
| Composed |1|5|1|4|
| Direct endpoint hash |1|2|4|4|
| Wrong source |1|4|1|3|

Adapted composed residual tree-g L2 .610→1.526, spike residual L2 .610→3.672, source effect now reaches much more actual soma events. Cue-only spikes1490→1276 (−14.4%), actual field dose1.5205→1.4566; within selected arms actual/wrong/hash dose matched. Composed correct-group nearest spikes improved in 2/3 seeds; on the second and third seed wrong source matched actual strict top1, aggregate5/9 vs wrong4/9, so **source-specific semantic superiority not robust**. Better physical sensitivity than stock, but cannot activate default. M330/331 and future fresh independent native checks should isolate whether contrast survives same source/wrong controls.
