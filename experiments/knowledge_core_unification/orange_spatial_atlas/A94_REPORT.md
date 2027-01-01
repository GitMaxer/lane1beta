# A94 | Analytic local SO3 generators and actual chronological C evolution

A93 constructs rotation blocks by deterministic interpolation of real
spherical harmonics. A94 derives them directly from bounded angular
momentum raising/lowering matrices, converts from complex to real basis,
and exponentiates the three skew generators. No full Clifford algebra,
no learned receiver, no coordinate decoding. Row convention:
T(B*A)=T(A)T(B); Lie commutator [Gx,Gy]=−Gz. Unit tests compare exact
generator matrices, interpolation, independent direct spherical
evaluation, near-pi and small rotations.

Alternative bounded Taylor row action uses degree l spectral norm
bound l||rotation vector|| and remainder bound
exp(x) x^(k+1)/(k+1)! <= 1e-12 per block (roundoff not included);
explicit fallback to matrix exponential above supported limit.

Actual 72 WISDM windows (3 fresh sampled panels, 12 phone/12 watch
per panel), 8,960 measured gyro increments. Both direct C64 paths
propagate each actual rotation increment; independently encode the
ordinary gyro-prefix directions as numerical reference. For each
window also compare aggregate rotation at 64/256/512 width with the
same local degree blocks.

| aggregate C width | median interpolation | median analytic expm | median Taylor | max expm numerical error |
|---:|---:|---:|---:|---:|
|64|2.019 ms|.165 ms|.213 ms|1.35e-14|
|256|14.189 ms|.421 ms|.509 ms|1.58e-14|
|512|42.078 ms|.734 ms|.794 ms|1.58e-14|

Analytic expm is much faster than interpolation (12.3×/33.7×/57.3×).
Full C64 path median expm12.426 ms vs Taylor14.504 ms; the
Taylor variant is numerically accurate but **slower**, not promoted.
Across 8,960 real increments and 71,680 local block applications,
no Taylor fallback, order maximum29, mean ~5.0. Maximum full path
expm error5.11e-14, Taylor6.58e-12 vs independent numerical code;
Taylor norm deviation4.20e-12. Physical measured endpoint chord
mean .04343, separate from numerical errors; no true pose claim.

These are isolated component CPU timings, not whole-organism
acceleration, energy or generic post-CA3 benefit. The mathematical
law transports C itself, including linear superposed representations,
without requiring a point reconstruction; mixture resolution still
requires distinct evaluation.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_spherical_rotor_generators --root /path/to/wisdm.
Source https://doi.org/10.24432/C5HK59 (pinned archive).
