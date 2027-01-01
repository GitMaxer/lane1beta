# A93 | Intrinsic spherical C and bounded direct rotation operators

A92 showed the known chronological gyro transport beats generic learned
metrics on WISDM device transfer. A93 represents that law intrinsically:
real spherical harmonics on S², normalized degree blocks Y_l, l=0..7
for 64 real coordinates. The degree addition theorem gives dot product
P_l(x·y). Nonnegative simplex weights learn a positive-definite isotropic
kernel from independently measured endpoint similarity, not token labels.
Inspired by spherical geometry/equivariance literature
https://arxiv.org/abs/1801.10130; not a reproduction of spherical CNNs.
The actual model is partial gravity direction, not complete SO3 pose.

Three fresh participant splits, phone fit→watch held and reverse, same
1,208 actual WISDM source windows. 9,216 pairs per split-type across
six panels (not independent subjects). Target is measured endpoint
gravity RBF similarity; predicted physical endpoint from known
gyro chronology, no endpoint fed to encode. Device-local axes, no
synchronized cross-device equivalence assumption.

Extend by degrees 8..15 (192 real coordinates) and 16..21 (228 real
coordinates +28 explicit zero pad = 512 total). Each band unit norm,
mixture coeff from FIT/CAL; C512 joint norm sqrt(3), no rescaling of
base. Numeric prefixes exact in 7,248 source instances per transition
(same 1,208 across six panels). Higher degree is not information:
mixture weights selected ~0–.00357 (256), ~0–.000414 (512).

| source geometry | mean within-device HELD RMSE | cross-device RMSE |
|---|---:|---:|
| exact physical predicted-endpoint RBF using FIT target scale | .027714 | .025649 |
| CAL-grid physical RBF | .040922 | .037966 |
| learned spherical C64 | .027761 | .025712 |
| nested spherical C256 | .027760 | .025714 |
| nested spherical C512 | .027763 | .025715 |

C64 represents the known physical metric almost exactly, not better
than exact physics. Neither extension helps. This is strong evidence for
intrinsic compact geometry when the law is known, and against gratuitous
dimension growth.

Direct bounded rotation blocks constructed from real spherical harmonic
interpolation on deterministic sample sphere (no target fitting).
36 actual gyro two-fragment rotation cases, C rotates without restoring
the underlying point. Max direct point error 9.44e-16, block composition
2.48e-15, orthogonality 3.78e-15; noncommutativity real (mean matrix
commutator norm .712), frame-co-rotation kernel max discrepancy 8.89e-16.
No full Clifford algebra. A94 compares analytic angular momentum
generators and bounded Taylor action to the interpolation reference.
No native runtime activation, complete orientation or semantic claim.

Reproduce: python -m experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_spherical_transport_atlas --root /path/to/wisdm.
Source https://doi.org/10.24432/C5HK59 (pinned archive).
