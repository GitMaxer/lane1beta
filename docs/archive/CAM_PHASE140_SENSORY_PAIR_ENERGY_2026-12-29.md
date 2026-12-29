# CXL — same-source vs distinct-source raw energy (reproduced)

Detached default-off experimental read mode. No early admission,
target injection, native activation, G3/CUDA/release or general
probability guarantee.

## Mathematical mechanism

For actual raw views x1 and x2 and resident anchors a_i, let
E_i1=||x1−a_i||², E_i2=||x2−a_i||², M=(x1+x2)/2, D=(x1−x2)/2.
E_same=min_i(E_i1+E_i2)=2||M−a_i*||²+2||D||².
E_distinct=min_{i≠j}(E_i1+E_j2), exactly computed with the two
best per-view ranks. Independent audit enumerates all distinct pairs.

Normalize by L_i, squared nearest raw resident spacing. Require
strict closest midpoint, absolute radius R=||M−a_i*||²/L_i,
runner-up ratio, maximum view residual/L_i, and signed conflict
margin C=(E_distinct−E_same)/L_i. The gap alone cannot establish
source plausibility; absolute support veto remains independent.
Optional T=||M−a_i*||²/||D||². Equal-covariance independent
isotropic Gaussian midpoint and half-difference make this an
F(d,d) diagnostic for a fixed true anchor, not a selected winner
or unknown correlated inputs. Noisy identical repeats abstain
in noise mode. Exact clean duplicates may pass other strict gates.

Research motivation: [Joint Bayesian verification, ECCV 2012](https://www.microsoft.com/en-us/research/publication/bayesian-face-revisited-a-joint-formulation/)
and [unknown-correlated fusion](https://ieeexplore.ieee.org/abstract/document/1021196).
No external trained model or their implementation imported.

## Exact reproduction

The interrupted original local CXL work was recovered from the
published CXXXIX parent. The reconstructed runtime source SHA-256
is identical to the original frozen source:
70bdade9294dd67d8b86362e306a3035dcfdbc500b21a238a860ede3d296f3db.
New physical acquisition reproduced the original entire uncompressed
raw JSON byte SHA-256 exactly:
25f4a5aae00d274d3ca7515379773aa16732ea80d94e5e9d1fb10447e309c239.
DEV checkpoint likewise matches:
b72ec9d32615742c5c0dd1fd55448e43482fea74247962207cf938af42dade91.
No claim of a preserved local copy; these are reproduced measurements.

DEV2221/2237, reserve2239/2243/2251, widths32/128 loads32/64,
IID/cluster/mixed density. 1440 actual learning ticks, 8640 DEV
and 133920 reserve physical read ticks. DEV noise0,.35,.7,1.,1.3;
reserve adds1.6. Matched independent, repeated and .9-correlated
controls and gain shift .6–1.4 at 1.0. All arms use two real read
ticks, no first admission. DEV policies locked before reserve.
Audit checks every actual input, raw energy, distinct-source
minimum, calibration grid, output digest and paired conditions.
Numerical energy residual <=5.69e−13.

| Independent reserve (5184 known,1296 unknown,1296 conflict) | Correct | Wrong | Unknown admitted | Conflict admitted |
|---|---:|---:|---:|---:|
| Cosine second-only |2652|0|0|665|
| Cosine consensus |2934|0|0|4|
| Euclidean second-only |2447|0|0|618|
| Joint radius |3260|0|0|0|
| Joint noise |3543|0|0|0|

Joint noise +609 (+20.76%) vs consensus and four fewer conflicts.
Joint radius +326 (+11.11%). Both abstain on ambiguous cases.
Noise method rejects all noisy repeated/correlated known pairs
(1728 each), gain shift reduces 553→438 correct of864 at noise1.0
(consensus441 both). Zero invalid on these controls in both
joint-energy methods. Not universal proof of safety.
First cosine top wrong326, second true206, midpoint true223;
neither joint-energy method actually admits any of those223
corrections. Next prioritize third actual observation at matched
three-tick budget rather than another confidence transformation.

To inspect the archive, concatenate part00–04 (24 MiB max per
part) and run tools/probes/cam_sensory_pair_energy_audit.py.

## Verification

Recovered runtime source hash and complete archived raw evidence
match the original exactly. 16 focused/archival tests passed on
the reproduced checkout. Broader CI is checked on the actual
published commit; no historical unpublished full suite result
is represented as a new verified result.
