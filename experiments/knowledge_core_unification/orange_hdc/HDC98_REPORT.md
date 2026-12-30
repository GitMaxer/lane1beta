# HDC98 — real physical native frame passive observation

Two independent actual detached 2×32 cortical MoE owners, native ExtendedChemistry updated with previous actual spikes and controlled synthetic outside inputs. 192 contiguous real 1ms tick frames each OFF and ON, 384 matched exact native export-state SHA, identical chemistry levels, identical emitted samples, 512 active spikes per seed each arm. The observer obtains the native current MeshChemicalSnapshot.plasticity_at receipt from the actual step; no learning/inference write, no simulated intermediary tick. Duplicate tick refusal exact native and observer state. Actual NMDA is native extended chemistry under controlled inputs; DA is explicitly externally controlled sinusoid as actual applied frame sample, not autonomous physiological DA.

| Seed | Lag | Actual NMDA observer centered NRMSE | Exponential DC | Prefix mean |
|---:|---:|---:|---:|---:|
|9811|8|.11648|3.36400|2.45668|
|9811|16|.11850|2.93907|1.90894|
|9811|24|.13899|.68179|1.13737|
|9813|8|.19918|3.41523|2.49756|
|9813|16|.19728|2.95170|1.91786|
|9813|24|.17737|.68576|1.13889|

Controlled frame DA delayed error .00157/.00362/.00448 vs exponential .414/.512/.546. Fixed approximate state128 bytes for two float64 channels vs exact32-tick ring512; dense shared coefficients576 additional bytes, thus no whole-memory gain for only two channels unless amortized/generated. Timings OFF4.04s/ON7.63s and OFF8.38s/ON6.58s under other running workloads: unstable, no throughput benefit claimed. Exact ring remains mandatory for fact/episode chronology. This qualifies passive component observation and narrow slow signal context but not whole Flat, actual energy or closed-loop modulation.

Independent actual detached external-gap preflight passed: one current frame observed then owner advances unobserved, subsequent observer step refuses before native state changes; previous state exact. First-day reconstructed constant differed from 1 by 1.1e-16, test checks explicit FP tolerance rather than claiming exact numerical sample reconstruction.
