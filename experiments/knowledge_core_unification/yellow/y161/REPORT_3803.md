# Y161 actual native coupled correction compact CPU score certificate
Y143 qualified same-owner seed3803 read-only corpus, exact actual
final W 21 native rank-one updates, actual source calibration deltas
and actual corrected wrapper read. Recomputed uncompressed actual
FP32 CPU torch dot byte-identical to recorded actual native scores
(max error0). Candidate mixed codec chosen only on actual acquired
source current probes, not wrapper outputs. Conservative per-column
bound includes correction storage error, read addition rounding and
gamma_516 FP32 dot-product term under full IEEE precision (not TF32,
not a vendor-agnostic GPU guarantee). All observed score differences
within that bound. Winner certificate is not semantic truth and
does not inject token.

| Codec | Payload bytes | Actual winner matches | Certified wrapper winners |
|---|---:|---:|---:|
| FP32 exact |74,592|36/36|36/36|
| FP16 |37,440|36/36|36/36|
| Int8 |19,008|36/36|31/36|
| Int4 |9,720|36/36|11/36|
| Source-only mixed |18,730|36/36|36/36|

11 int4,20 int8,5 FP16, 0 exact FP32 fallback. Payload reduction
74.89%, incl scale and error metadata (not whole model). All
36 actual calibrated native first winners reproduced,24 correct
as original actual completed speech. Quantized values are only
evaluated on actual native recorded reads, NOT run as new full free
generation. No guarantee for other read histories; uncertified
future read must use exact fallback or disable compressed correction.
Independent3809 test only after actual native Y143 receipt complete.
No default/main/shared.
