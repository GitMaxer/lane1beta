# P36 — the gains do not add independently
Three native A72 arms, 3,476 ticks,421 scored SLL updates,120 free
calls. Exact pristine matched stock, fixed source/interleave dose.
| Held route | Stock | Interleave P30 | Adaptive P26 | Combined |
|---|---:|---:|---:|---:|
| 2963 context | 6/16 | 8/16 | 8/16 | 8/16 |
| 2971 context | 7/16 | 8/16 | 8/16 | 7/16 |
| 2971 fact | 0/16 | 4/16 | 5/16 | 5/16 |
All three 8/8 matched paired inputs/reads/full-score vectors distinct;
zero fully correct pairs. Actual joint mature prefix counts 22,18,16
of 70,67,68 STOP updates. No additive benefit; simpler individual
candidates preferred for further qualification, not automatically
activated. No default, GPU, or production source change.
