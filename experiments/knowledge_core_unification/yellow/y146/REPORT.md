# Y146 compact source correction, represented full-vocabulary certificate
Same two independently qualified native Y108 stocks; exact Y145 joint
source calibration, full actual 516×50,257 W and actual current reads.
FP32 represented correction addition, FP64 full-vocabulary read score.
Certified quantized winner if its margin exceeds conservative error
bound times winner-plus-max column norm, with FP32 addition allowance
and FP64 norm/dot safety. Certificate is unquantized winner agreement,
not truth, and does not establish exact FP32 hardware bit parity.
Both independent outputs rechecked after tightening numeric norm bound;
all reported metrics and selected source codecs unchanged. Two focused
codec/zero/tie tests PASS.

| Encoding | Payload B/36 rows | Empirical held winner parity (both) | Certified 3803 / 3809 |
|---|---:|---:|---:|
| FP32 + error metadata |74,592|72/72|36/36, 36/36|
| FP16 |37,440|72/72|36/36, 36/36|
| Int8 per-row scale |19,008|72/72|33/36, 35/36|
| Packed Int4 scale |9,720|72/72|10/36, 11/36|
| Source-only mixed |17,964 / 17,194|72/72|36/36, 36/36|

Select smallest certified source-only codec, before any held read:
3803 10 int4,23 int8,3 FP16; 3809 11 int4,23 int8,2 FP16.
Mixed payload reductions 75.92% and76.95% versus FP32 (including
scale/error metadata, excluding owner, row provenance and Python object
overhead). Held source-independent check certifies all72 actual observed
candidate winners, still only 38/72 correct first content. Int4 empirical
parity is not certificate; uncertified future read must fail closed or
retain full fallback. No cold query or live/native output implication.
No default/main/shared.
