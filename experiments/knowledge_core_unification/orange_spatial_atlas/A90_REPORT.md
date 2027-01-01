# A90 | Portable learned phase chart and direct local continuous update

A89 serializes actual fitted frequencies, weights and normalization.
A90 implements independent LPC1 chart wire with sparse support, exact
FP32 coefficients, canonical checksum, calibration manifest pin
(FIT/CAL source IDs and pair split, observed feature/target definition)
and source archive pin. PhaseObservation supplies the separate raw 19
coordinates, identity and epoch. PhasePoint contains only derived
readout-neutral C64 bytes and chart/observation pins, authority false.
No HKB/ZAP token or output is created from this chart.

Same held A89 source events and paired physical outcome target, decode
actual FP32 normalization from raw observed coordinates, not only
pre-normalized phase input. Dense and CAL-selected constrained charts:

| seed | dense / selected LPC1 bytes | dense / selected HELD kernel RMSE |
|---|---:|---:|
|14101|4552/1827|.178366575/.182173111|
|14102|4552/2345|.175823011/.178190050|
|14103|4552/2705|.165313837/.171283146|

All HELD kernel RMSE deviations from original FP64 trained model
≤2.4e-9; max C norm error ≤6.0e-8. 340/340 cold independent process
point payloads exact (170 source points per arm). The portability
claim applies to this numerical environment, not all BLAS platforms.

Actual held sensor coordinate groups swapped between observed source
records in **numerical** modality mutations (not newly witnessed hybrid
physical states). In both arms 340/340 exact repair/restoration with
independent full C rederivation, 340 stale point refusals per arm.
Selected sparse charts protect 8,160 unrelated real coordinates
bitwise; dense zero. Only supported local planes recalculated; strict
full verification retained. Unit test covers wire, foreign source,
tampering and nonconsecutive revisions. This is continuous geometry
from actual learned metrics, not table-based semantic storage or a
truth authority. No runtime change or native permission.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_learned_phase_chart --hapt /path/to/uci341.zip.
Source https://doi.org/10.24432/C54G7M (pinned archive).
