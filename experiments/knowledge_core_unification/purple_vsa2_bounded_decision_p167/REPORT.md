# P167 — Bounded exact decision path: qualified prototype

Independent fresh actual source fixtures, exact integer score SHA vs P147 full raw scores and P166 raw FP32; raw source support index contains only evidence positions and re-evaluates witness groups. Candidate-only hot path chunks ≤128; no Python full-score tuples or result cache. Conflict/revoke, stale pins, full P163 parity.

| Seed | Keys | D | Raw scores audited | Direct speedup | Peel speedup | Peak score matrix B |
|---|---:|---:|---:|---:|---:|---:|---:|
|10753|144|256|20736|3.26×|3.34×|73728|
|10753|144|512|20736|3.01×|2.61×|73728|
|10753|240|256|57600|4.69×|2.27×|122880|
|10753|240|512|57600|5.83×|4.19×|122880|
|10753|384|256|147456|7.02×|2.98×|196608|
|10753|384|512|147456|5.82×|6.51×|196608|
|10759|144|256|20736|3.25×|2.65×|73728|
|10759|144|512|20736|3.06×|2.85×|73728|
|10759|240|256|57600|4.99×|3.14×|122880|
|10759|240|512|57600|6.11×|4.10×|122880|
|10759|384|256|147456|6.90×|1.93×|196608|
|10759|384|512|147456|6.24×|4.30×|196608|

Both gates pass. Exact score SHA over 903,168 global scores. Final D256 direct 7.02×/6.90× against P166 raw-score FP32, peeling 2.98×/1.93×; raw scores can be audited without materializing full Python arrays. Peak score matrix 196,608 B at 384 vocab vs 589,824 full; additional code/partition scratch not included. No default/neural ticks.
