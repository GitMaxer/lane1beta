# L2 — подбор распределения 64D по калибровке и робастности
Frozen engineering V1 exact typed fixed encoding, independent detached source worlds. All layouts 64 FP32 /256 bytes (only compact vector; ledger metadata separate), 5 layouts from 8 to36 identity dimensions. 128 and512 enrolled opaque anchors, 64 unregistered per CAL/HELD distinct; literal evidence A/B/role/context/path. No native learning, no autonomous inference. 3/3 tests PASS.

L2A (5603/5623/5641): selection on medium-noise CAL favors 8D identity in 5/6 worlds, 16D in 1. Medium held composite: selected .9612 (128), .9629 (512); V1 default20D .9526/.9553. But strong noise .20: 8D .8780/.8352, default .8982/.8825. Threshold trained to have zero false accept on CAL is not a general guarantee; medium held 8D at512 only553/1536 accepted correct, 3 unknown false accepts; default1515 correct, zero unknown false on that panel. A compact vector is not identity authority. 

L2B fresh seed5669/5683/5693, rule frozen before result to maximize worst CAL composite across three noise levels. All 6 medium-only selections again choose 8D. Robust selections 128:28/36/16D;512:20/36/28D (no single universal width). 
| Workload | Selection | held medium .08 | held strong .20 |
|---|---|---:|---:|
|128|medium-only|.9612|.8495|
|128|robust CAL|.9482|.8781|
|128|default20|.9527|.8668|
|512|medium-only|.9563|.8148|
|512|robust CAL|.9427|.8626|
|512|default20|.9498|.8572|

At strong noise robust has 0 held false unknown/wrong-known accepts across both workloads and all six worlds; medium-only 1 wrong known in 128. At medium robust still 1 false unknown in512 (not proof of refusal on new worlds). Tradeoff: optimize for observed noise/occupancy distribution, not hardcode 8×8 or force smallest anchor; maintain conservative identity authority separate. A/B/role/path labels were given observed literal fields, so detached readout metrics are not knowledge acquired by organism. Fitting actual source split and selection excludes held data, all raw vectors 64D and fixed seed; actual timed CPU proxy not energy or physical ticks.
