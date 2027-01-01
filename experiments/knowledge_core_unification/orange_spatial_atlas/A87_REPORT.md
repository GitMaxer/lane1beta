# A87 | Full observed waveform geometry vs flat in acquired native CA3
Three fresh native HAPT seeds, existing detached Blue phase-split scope,
actual 10/21 natural full acquisition (3,3,4 categories per seed). All
source arms share FIT waveform PCA32 bounded coordinates; local paired
harmonic, dense mixed harmonic, flat and shuffled-source control, CAL
selects source kernel bandwidth and a common norm-preserving angle.
Each owner 420 training, 70 acquisition probe, 328 actual decision ticks;
564 phase receipts total, full 50,257 candidate pool. No runtime edits.

Held first-token result, 24 observations (15 qualified acquisition
category subset):
| arm | exact /24 | qualified /15 | mean margin |
|---|---:|---:|---:|
| base |7|7|-.14457|
| local harmonic |10|10|-.01383|
| dense harmonic |10|9|-.02700|
| flat same source |11|11|-.00857|
| wrong source |7|7|-.14364|

All interventions changed spike count trajectories on 8/24 observations
(third owner only). Physical source kernel CAL mean flat .18556,
dense .24025, local .36130. Receiver source restriction and actual
physical evidence do not demonstrate harmonic superiority over flat.
This is meaningful first-token causal comparison, not free natural
joint generation, newly grounded knowledge or a production default.
Reproduce with benchmark_waveform_ca3_atlas.py and pinned HAPT/BPE assets.
