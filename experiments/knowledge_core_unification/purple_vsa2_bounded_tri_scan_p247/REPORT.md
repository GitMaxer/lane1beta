# P247 — Per-hypothesis exact bound: compute-count improvement but latency NO-GO

Fresh native BPE source owners11809/11813, same 256 identity codebook, D256/512. All 1152 raw dual top-two score/qualification parity vs P229; all final decisions parity also P245, 864 correct/288 refused. Per-hypothesis rail bound skips checksum work whenever upper bound cannot overtake current second score. Branch overhead outweighs saved popcount evaluations.

| Seed | D | exact P229 median / p95 ms | P245 early median / p95 ms | pruned median / p95 ms | executed checksum fraction | early fallback median / p95 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 11809 | 256 | 22.13 / 37.74 | 16.45 / 33.31 | 33.70 / 47.50 | 29.1% | 32.52 / 45.04 |
| 11809 | 512 | 34.23 / 55.19 | 26.91 / 56.64 | 41.38 / 60.05 | 69.0% | 53.77 / 78.81 |
| 11813 | 256 | 22.00 / 37.70 | 15.31 / 32.51 | 33.61 / 50.06 | 30.1% | 29.39 / 45.08 |
| 11813 | 512 | 33.60 / 47.28 | 26.09 / 50.57 | 40.77 / 62.06 | 67.0% | 49.46 / 62.06 |

Gate FAIL. At D256 69.9–70.9% checksum evaluations skipped yet 0.46–0.49× strongest median speed; D512 31.0–33.0% skipped, 0.64–0.65×. (Counts of executed rail-score calculations, not energy or total operations.) P245 early remains faster at median, but at D512 its p95 is 2.6–6.9% worse than P229 in these fresh panels; full P229 remains appropriate for raw top2 or low-tail latency. P252 will test safe query-mode dispatch to avoid double scans on weighted mixtures, without altering decisions. Exact parity unit2 widths. No default, no physical ticks.
