# A86 | Fixed early observation and withheld real future sensor windows

A85 used near-terminal gravity. A86 uses only before + first 50 measured
motion samples (1 second), future targets measured at [70:80] and
[95:105] samples. The fixed availability criterion >=110 selects 165/174
events, no actual future time/duration fed as a feature. Target is six
scaled measured accelerometer/gyro channels at each future window
(not ground-truth orientation). Same participants reused across three
fresh 12/7/10 participant-disjoint splits, 171 total HELD event instances.

All 64D receiver inputs fit the residual to observed terminal
persistence using common FIT/CAL ridge grid. Compare degree-2
logsignature, first-level+anchor, DCT, moments, PCA64, FPE, and
order-only reverse/shuffle of samples 10:40 preserving the terminal
10 samples and multiset. The perturbed input is a diagnostic against
actual observed output, not a measured physical intervention.

Mean HELD MSE of scaled future measured channels:
| input | MSE |
|---|---:|
| terminal persistence | .11380 |
| linear extrapolation | .48770 |
| first-level+anchor | .05755 |
| full ordered signature | .06282 |
| retrained reversed / shuffled | .06457 / .06334 |
| DCT64 | .06346 |
| moments64 | .06540 |
| PCA64 | .08744 |
| signature FPE64 | .07247 |

First-level improves persistence by 49.4%; full ordered signature by
44.8%, but loses first-level on all three seeds. In the SAME fitted full
signature model, reverse/shuffle test changes MSE to .06201/.06222
(slightly better), not evidence of genuine chronology dependence.
DCT same-model reverse gives .06715 vs .06346 raw, but this is not
a physical causal outcome. Higher-order area and FPE do not improve
this specific forecast. Preserve source observation geometry independently
of fitted forecast adapter; avoid promoting mathematical order alone.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_prefix_forecast_atlas --hapt /path/to/uci341.zip.
Source https://doi.org/10.24432/C54G7M (pinned archive).
