# P252 — Exact query-mode dispatch: borderline latency no-go

Two fresh actual BPE owners, 256 identities, D256/512, 336 probes/group (1,344 total). Exact final decision parity across P229/P245/weighted dispatch, shared one codebook. Original common panel 864 correct/288 refused/0 wrong; additional 192 variable erasure/mixed stress probes have no assigned target (numeric accept is not factual or semantic success). Dispatch pure ±1 to P245, any erased or weighted coordinate to P229. No new admission/rejection rule.

| seed | D | P229 median/p95 ms | P245 median/p95 ms | dispatch median/p95 ms | fallback P245→dispatch |
|---:|---:|---:|---:|---:|---:|
| 11851 | 256 | 22.16/36.78 | 15.69/39.18 | 16.63/33.45 | 63→21 |
| 11851 | 512 | 33.47/48.56 | 26.82/63.17 | 28.19/51.12 | 53→8 |
| 11857 | 256 | 21.62/33.72 | 15.70/38.61 | 16.06/32.57 | 56→17 |
| 11857 | 512 | 36.34/55.69 | 26.76/70.65 | 27.69/50.06 | 51→5 |

Gate **NO-GO** strict all-group latency: second owner passes; first D256 median 5.97% above early threshold, first D512 p95 5.28% above direct comparator threshold. Dispatch cuts fallback, improves P245 tails, but misses stated bound narrowly. At 11851 D512 erasure stress24/24 admitted numerically and variable mixed4/24 admitted numerically; no assigned factual target or authority. Next refinement P256 distinguishes erasure-only from actual weighted mixtures, retaining early for erased-but-single-weight queries. No physical ticks or native default. Unit1 pass.
