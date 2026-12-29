# Stage07 — native train-only phase calibration changes relational geometry
Known stage03 seeds1973/1979, same fresh owners and actual matched training schedule; existing fit_phase_map calibrated on four active training prompts only (no responses or heldout). Eleven BPE sites; only 0,2,7 vary in either training family, corresponding to name sites and question contrast. Identical calibration/owner installed in control and phase arm, same all-modules native training. Control reproduces historical actual stock 64/64 raw token decisions/full rank/ticks. Native phase mode on both train and generation, no symbolic relation output.

| Actual target + EOS | 1973 consistent | 1973 phase | 1979 consistent | 1979 phase |
|---|---:|---:|---:|---:|
| Train active /4 | 2 | 2 (2 eventless) | 2 | 1 |
| New-object active /4 | 2 | 3 | 2 | 1 |
| Same-object passive /4 | 1 | 2 | 2 | 2 |
| New-object passive /4 | 2 | 2 | 2 | 2 |
| Total /16 | 7 | 9 | 8 | 6 |

Actual both-correct opposite assignments 0→4/8 on 1973, 0→0/8 on 1979; opposing questions 0→2 and 0→0. Heldout actual 5→7/12 and 6→5/12. **Native read geometry direction flips:** phase mean same-semantic paraphrase read cosine .843 vs actor reversal .696 on 1973 (six jointly eventful pairs each); .871 vs .799 on 1979 (eight each); control .936 vs .987 and .895 vs .974. Actual opposing question phase chosen cosine .169 and -.059 (control .934/.920). Raw lexical cue not fixed, selected actor-swapped CA3 poles remain identical 8/8 for both phase arms. Phase produces useful separation at physical read despite persistent sparse attractor alias; no universal accuracy gain. 1973 two trained events fail availability, 1979 all eventful but accuracy reduced. This is a geometric result on actual observed read, not semantic invariance/efficacy. Need jointly address availability, CA3 selection and readout learning. Combine phase with order-sensitive CA3 law only as controlled factorial after independent replication, not automatic promotion.
128 native free, 927 eval ticks, 1440 train/278 updates, 8 exact group restores, 128 source/cue qualified, guards exit0. No production default.
