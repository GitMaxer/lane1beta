# HDC234 — rank-two quantized preservation factors, certified winner

Same historical exact archive data HDC227–233, 204 original scored updates replayed and first-score pins rechecked. Rank2 from predeclared TRAIN feature SVD, no target IDs in fitting; retain full small FP64 coefficient projection, omitted max bounds and measured TRAIN reconstruction-error blocks. Compare fixed FP32/16, rowwise INT8, block256 INT8, packed signed INT4 block256. Strict lower/upper score winner certificate vs full FP64 rank4 ridge, all actual omitted/quantization errors checked against envelope. No native return or new actual independent owner.

| Rank2 score row format | Logical stored payload incl. FP64 projection/scale/error metadata | All 18 actual old first winners | All 24 held noise probes |
|---|---:|---:|---:|
| FP32 |418,600 B|18/18 certified|24/24 certified|
| FP16 |217,572 B|18/18|24/24|
| INT8 row |117,074 B|18/18|24/24|
| INT8 block |123,346 B|18/18|24/24|
| packed INT4 block |73,090 B|18/18|24/24|

Packed INT4 uses actual 4-bit values (odd final record padded) and 256-token scale + exact max error per row/block; reconstructs from bytes, not a fictional tensor size. Compare HDC232 dense rank4 FP64 payload 1,624,736 B: **22.2× smaller logical residual** for this audited query set (73,090 B). Worst actual old max error bound for INT4 ~.01711 raw8921, .01034 raw9081, .00792 signed9081; strict per-column bounds still separate correct winner. Actual normalized margin certifies first winner only, not score vector equality or semantic correctness at inference. On new unqualified or close-tie queries refusal/fallback needed; dense fallback must separately be retained if offered. No runtime/memory RSS/energy claim or automatic activation.

Initial test invocation module import refused (file present on subsequent check); kept log and reran exact same files, 2/2 tests passed including packed odd length and interval enclosure. [Raw evidence](HDC234_RESULTS.json), [preregistration](HDC234_PREREG.md).
