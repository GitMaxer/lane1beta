# P256 — Erasure-only dispatch, strict latency NO-GO

Fresh11951/11957, D256/512, same 336 actual BPE-source queries per cohort and 256 identities. All1,344 final numeric decisions agree across P229/P245/P252/P256; one packed codebook. Common panel 864 correct/288 refused, no wrong; 192 stress numeric probes not assigned semantic target. Retain early for erased-but-single-weight queries.

| owner | D | P229 median/p95 ms | P245 early median/p95 ms | P252 median/p95 ms | P256 median/p95 ms | fallback P252/P256 |
|---:|---:|---:|---:|---:|---:|---:|
| 11951 | 256 | 19.90/33.71 | 15.77/44.04 | 15.71/32.65 | 16.26/32.26 | 20/20 |
| 11951 | 512 | 33.83/50.38 | 26.60/64.58 | 27.51/52.80 | 28.09/54.14 | 9/9 |
| 11957 | 256 | 20.72/33.22 | 16.15/41.33 | 16.72/32.62 | 16.61/34.19 | 16/16 |
| 11957 | 512 | 35.08/49.83 | 26.61/60.47 | 29.30/54.95 | 27.07/51.61 | 8/8 |

Gate FAIL: owner11951 D512 median +5.58% vs P245, p95 +7.46% vs P229; P256 tail improves in only 2/4 groups relative to P252 (required ≥3/4). Fallback identical to P252 since erased-only cases already certified. No further dispatch optimization justified on current benchmark. Use strong exact P229 for raw top-two and predictable tails, P245 only with query-workload/median priority and exact final-decision contract. Neither supplies factual authority. No physical ticks or default. Unit1 pass.
