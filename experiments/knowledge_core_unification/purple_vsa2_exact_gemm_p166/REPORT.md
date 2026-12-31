# P166 — Exact bounded FP32 GEMM: correctness PASS, strict speed gate mixed

CPU FP32 exactness bound: per product integer |≤8|, every partial sum ≤4096, well within 24-bit precision. Actual fresh source fixtures, full global score arrays verified exact against existing integer path and sampled independent scalar; vectorized top-two exact reverse tie policy.

| Seed | Keys | D | Raw scores | Direct int/FP32 | Peel int/FP32 |
|---|---:|---:|---:|---:|---:|
|10741|144|256|20736|3.46×|1.89×|
|10741|144|512|20736|2.56×|2.83×|
|10741|240|256|57600|3.16×|2.48×|
|10741|240|512|57600|3.36×|2.73×|
|10741|384|256|147456|1.62×|2.15×|
|10741|384|512|147456|2.95×|2.74×|
|10747|144|256|20736|3.27×|2.23×|
|10747|144|512|20736|2.69×|2.71×|
|10747|240|256|57600|2.69×|2.70×|
|10747|240|512|57600|3.33×|2.36×|
|10747|384|256|147456|2.43×|2.12×|
|10747|384|512|147456|2.50×|2.32×|

All 903,168 integer scores exact; all statuses and P163 results exact. Final direct speed gate one D256 seed 1.62×, other ≥2×, so strict gate mixed. Final peeling 2.12–2.74× across both widths/seeds. Float temporary dense matrix and full raw score Python tuples cost memory/time; hot Candidate API can avoid building full raw score output when caller does not need it. No GPU TF32 claim/no default.
