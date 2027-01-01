# Y146 compact source-specific correction and certified represented winner parity
Y145 joint inverse drift bank stores 516 FP32 coordinates per authorized
source. Test smaller bounded encodings without replacing native learning.
Use exact actual Y145 archived Y108 two-owner source calibration and full W,
corrected actual represented wrapper reads. FP16, symmetric int8 per-row
scale, packed symmetric int4 per-row scale. Exact signed packing and
finite/range checks, store FP64 L2 quantization error upper bound. Source
row binding/epoch remains mandatory. Evaluate each codec full-vocab
winner agreement and target accuracy vs uncompressed actual candidate,
plus rigorous conservative certificate: if corrected quantized winner
margin exceeds E*(||w_winner||+max_j ||w_j||) plus numerical slack,
represented full-precision winner cannot change. E includes measured
correction quantization norm and conservative FP32 addition allowance.
Certificate is score parity, not truth. Use actual current trained source
read only to select smallest passing codec; no held wrapper labels or
held outcome in choice. Hold-out wrapper certificate separately,
no guaranteed unseen input; if certificate fails don't enable compressed
native read without exact fallback. Report payload-only bytes (scale,
error metadata included), not whole model size. No native release/default
or main/shared changes.
