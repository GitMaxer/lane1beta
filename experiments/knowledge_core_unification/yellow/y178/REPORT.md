# Y178 portable source-only full pipeline, exact actual parity
Two independent actual Y143 source calibration archives and
original final W chain, all72 actual prior/current source FP32
pairs with same qualified row, source target and actual post
feature digest. Native scalar alpha0/.25/.5/1 rules reproduced
instead of unqualified joint coefficients. Full vocabulary
FP64 affine score tiles, two matrix products vs four, direct
fallback at ambiguous tie or threshold. All72 original selected
alpha and correction bytes exact (including signed zeros),
native margin maximum errors 1.07e-14/1.16e-14, zero actual
ambiguous fallback. Original source-only global codec decisions
preserved on every nonzero row; exact signed-zero mask on zeros.
Packed payload exact Y167/Y176 17295/14014 B. Actual 72 full
read+score digests match Y176, per-rival proof and one projection
each with no correctness oracle. 3 focused scalar tests PASS.
 
| Seed | Native source calibration parity | Direct 4096 tile median ms | Affine 1024 tile median ms | Speed ratio |
|---|---:|---:|---:|---:|
|3803|36/36|196.36|100.67|1.95×|
|3809|36/36|196.80|83.14|2.37×|

5 alternating CPU single-thread calibration-only sequences;
peak Python tracemalloc35,364,696→9,658,456 B (−72.69%).
Compared direct tiled baseline, not actual end-to-end organism.
Pure portable Y176 package now covers source-only scalar
calibration, compressed-only storage, score certificate and
read-only projector lease without retaining original source
correction vectors in returned bank. Source permission is a
native caller responsibility, no default hook/main/shared.
