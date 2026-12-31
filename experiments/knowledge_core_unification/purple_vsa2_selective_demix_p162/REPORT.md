# P162 — Selective sequential repair: exact capacity, speed gate NO-GO

Fresh two source fixtures, precompiled packed direct global256 first, demix only pages with a numerically refused requested key. Exact parity full P161 normal, retained all prior accepted, conflict/revoke parity, 192 negative receipts refuse. No M mutation or persistent result cache.

| Seed | Keys | Request | Fallback pages | Key rounds | Full ms | Repair ms | Direct512 ms | Full/repair |
|---|---:|---|---:|---:|---:|---:|---:|---:|
|10709|144|all|8|288|60.19|32.37|15.35|1.86×|
|10709|18|subset|1|36|57.06|3.98|1.94|14.35×|
|10709|240|all|12|432|226.77|122.75|57.73|1.85×|
|10709|30|subset|2|72|204.16|19.71|7.18|10.36×|
|10709|384|all|26|936|570.47|389.05|144.16|1.47×|
|10709|48|subset|4|144|580.77|61.85|19.80|9.39×|
|10711|144|all|4|144|55.57|20.24|13.77|2.74×|
|10711|18|subset|0|0|85.44|2.10|2.67|40.60×|
|10711|240|all|11|396|153.95|80.12|38.22|1.92×|
|10711|30|subset|1|36|214.44|11.55|6.40|18.56×|
|10711|384|all|25|900|593.32|384.49|153.11|1.54×|
|10711|48|subset|9|324|568.53|115.95|19.77|4.90×|

Final 768/768 distinct keys, all old retained, no wrong/false acceptance, 50% signal+packed code bytes vs D512. Full-request speed at final scale only 1.47–1.54× vs sequential full demix, misses ≥2× gate, still slower than direct512. Subset full-demix comparison intentionally reconstructs whole snapshot; strong direct512 timings also reported. Next layer-wise parallel peeling subtracts all independently veto-checked direct winners together. No default.
