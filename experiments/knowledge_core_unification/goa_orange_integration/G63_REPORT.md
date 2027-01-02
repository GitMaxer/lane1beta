# G63 — batched exact pair certificates, speed/scratch tradeoff

Vectorize fixed-order breakpoint proposals with bounded named-array scratch,
verify each in original scalar order. Logical checked pairs match; actual
speculatively computed pairs explicitly counted against aggregate source
adapter numerical work cap. At tight aggregate cap speculative tail can
reduce later candidate certifications (safe ambiguity); scalar fallback
when batch scratch cap insufficient. Scratch proxy is batch arrays
only, not total working memory/RSS. No source or authority change.

11/11 focused tests. Actual HKB 18 panels: every scalar vs batched source
frame, recipe, candidate state and certificate exact except work telemetry.
Same144 live reads per regime; contradiction/exclusion scalar60→batch360
actual terms and median .95/1.02× CPU, feasible360→360 and1.10×.
Small source-current cases no consistent latency advantage.

External actual motion descriptors, same G61 10,368 partial candidates:
**10,368/10,368 exact scalar/batched decision+proof**, all false states
zero. Added safe exclusion counts unchanged; dual remains stronger
logical proof but slower than batch pair in this numeric campaign.

| Missing | Scalar→batched wall | Batch / scalar actual pairs | Max batch array proxy |
|---|---:|---:|---:|
| random10 | 3.967→2.134s (1.86×) | 16,828/15,763 | 266,784B |
| random25 | 7.649→3.663s (2.09×) | 37,912/35,037 | 464,800B |
| random50 | 13.362→6.441s (2.07×) | 63,476/61,326 | 721,952B |
| whole device | 9.955→4.589s (2.17×) | 50,960/45,975 | 127,904B |

Full dual 3.435/6.631/11.177/8.376s with slightly stronger exclusion
counts (+5/+12/+18/+22 vs pair). Vectorized pair is a useful exact
numerical opt-in on larger batches, not always appropriate for tight
aggregate work or when first pair certifies promptly. No blanket default,
HKB fact, graph, physical source, or native execution claim.
