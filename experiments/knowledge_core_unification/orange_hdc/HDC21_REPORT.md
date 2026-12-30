# HDC21 — active-only exact SBC score cache

Removes resolved/proof-exhausted keys from score matrix and full rebuild, preserving ordered active set. Bounded signed int32 score cache halves score array; exact per-row integer bound checked on every residual update. C++ kernel source only. 32 panels ×2 policies, 4 exact implementations compared (reference, HDC20 old full-roster incremental, active64, active32), all verified sets, proof counts, round logs, residual certificate identical. Shadow test independently recomputes full active scores every round across 3 geometries, both integer widths, revision/retraction and perturbed negative detached counters.

| M | blocks | policy | reference / active32 CPU | old incremental / active32 | logical matrix+postings 64→32 bytes |
|---:|---:|---|---:|---:|---:|
|512|16|all|1.08×|1.10×|569408→307264|
|512|32|all|1.05×|1.27×|614528→352384|
|1024|16|all|1.00×|1.11×|1126464→602176|
|1024|32|all|1.04×|1.17×|1204352→680064|
|512|16|priority|1.79×|1.09×|569408→307264|
|512|32|priority|1.33×|1.23×|614528→352384|
|1024|16|priority|1.60×|0.91×|1126464→602176|
|1024|32|priority|1.82×|1.14×|1204352→680064|

Active-row fix removes earlier all-path slowdown, but reference improvement is only 0–8% and some variance. Main gain: ~44–47% lower persistent score+key+posting payload vs int64. Temporary compaction copies not included, not RSS. Priority remains rejected as default; exact active32 is optional when persistent score inventory memory matters, not a universal CPU acceleration. Keep existing batch reference and source proof gate. This closes the measured score-cache inefficiency investigation before choosing new priorities.
