# A92 | Cross-device observed physical metric: explicit law beats learning

A88 learned a useful HAPT future-similarity metric. A92 independently
tests a different real source: WISDM 1,208 qualified aligned gyro/start
and independent quasi-static endpoint acceleration gravity proxies
(51 participants). Use 19 measured source coordinates (start gravity,
total/segmented angular increments, duration, path length, speed
statistics); endpoint proxy is used only as training similarity target
and held evaluation. Sensor axes are device-local, gravity is partial
orientation only, no synchronized cross-device paired knowledge.

Three fresh participant-disjoint partitions (25 FIT, 12 CAL, 14 HELD).
For each seed train phone-only and watch-only, test within each held
device on disjoint participants. Pair comparisons within device, not
alignment of watch/phone physical coordinate frames. Six panels,
9,216 pairs per split-type (FIT/CAL/in-device/cross-device). Fit scaling
and target distance from FIT only. CAL chooses checkpoint/scale.
Strong comparator: known chronological SO3 gyro transport applied to
measured initial gravity, RBF over its predicted endpoint, same target
scale; no learned endpoint output.

| Source method | Mean held within device RMSE | Cross device RMSE |
|---|---:|---:|
| flat RBF | .30878 | .38465 |
| learned PSD metric | .14620 | .17130 |
| learned dense FPE C64 | .14478 | .16822 |
| learned retentive C64 | .15254 | .17606 |
| chronological physical rotor | .02587 | .02436 |

Learned harmonic geometry transfers better than flat but only modestly
beats PSD. The physically structured chronological rotor is decisively
better than all generic learned metrics (mean cross-device error ~6.9×
smaller than dense). Learning is not a replacement for a known physical
law; preserve it in C as explicit continuous transport rather than
forcing a learned summary. A93 tests intrinsic spherical harmonic
representation and bounded rotation blocks of that law. No native
integration or broader semantic transfer established.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_transfer_physical_metric --root /path/to/wisdm.
Source https://doi.org/10.24432/C5HK59 (pinned archive).
