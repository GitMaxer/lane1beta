# P169 — Global vectorized exact layer peeling: qualified scale and speed prototype

Independent fresh actual source fixtures from 384→768→1536 global competitors. Exact CPU FP32 score chunks, globally schedule unresolved keys while preserving each sealed page residual. Raw evidence veto per key, no cross-page mixing, no persistent output cache. P163 output exact at all stages and lifecycle, score sample SHA exact integer comparator.

| Seed | Keys | Direct512 | D256 global peel | Added rounds/layers | P163 ms | Global ms | Direct512 ms | P163/global |
|---|---:|---:|---:|---|---:|---:|---:|---:|
|10781|384|382|384|26/1|16.04|8.74|8.94|1.83×|
|10781|768|766|768|91/1|71.79|18.83|17.90|3.81×|
|10781|1536|1530|1536|231/1|447.57|86.81|95.68|5.16×|
|10789|384|384|384|32/1|14.55|6.28|6.90|2.32×|
|10789|768|768|768|97/1|60.30|24.51|20.33|2.46×|
|10789|1536|1533|1536|225/1|474.91|93.05|96.49|5.10×|

Both gates PASS, fresh final 3072/3072 versus direct512 3063/3072; all previously correct retained, 384 negative source controls refused, no wrong/false acceptance, conflict/revoke local exact. At 1536 keys global vectorized 5.16×/5.10× faster than strong P163 using same P167 direct path; 1.10×/1.04× faster than direct512 on these full CPU numeric batches, while signal+packed code bytes half (262,240 vs 524,480). One global repair layer in both final seeds. Source qualification time separately ~0.81–0.88 s final. No physical ticks/default.
