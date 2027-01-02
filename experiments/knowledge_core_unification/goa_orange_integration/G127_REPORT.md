# G127 — fast outward shared-minimum certificate

Same locked 72 HELD queries as G126. Exact sweep enclosure verified before aggregation. Fixed-depth indicative CPU milliseconds (independent / exact correlated / fast correlated):

| depth | exact set resolved (independent / exact / fast) | median ms |
| --- | --- | --- |
| 0 | 0 / 0 / 0 | .576 / 4.346 / 1.217 |
| 2 | 0 / 0 / 0 | .609 / 24.682 / 1.333 |
| 4 | 1 / 8 / 8 | .681 / 18.683 / 2.196 |
| 8 | 51 / 65 / 65 | .696 / .667 / .664 |
| 12 | 72 / 72 / 72 | .698 / .632 / .620 |

Optional progressive path, same cap and independent source cells: cap4 3→12 /72 certified exact sets, mean 569.33→560.89 source bits, 182.81→182.15 packed wire bytes, median78.08→106.44ms. Cap8 63→67/72, mean911.11→817.33 bits (10.3% lower),225.39→213.69 packed wire bytes (5.2% lower),159.45→171.63ms. No CPU improvement over simple independent path overall. Default stays independent: optional tradeoff only. Fixed-depth shared-minimum computation is substantially faster than exact rational oracle at coarse depths, not universally faster than independent.

Full G127_RESULTS.json, protocol and benchmark_fast_correlated_wisdm_progressive.py. No source-current fact, native execution or semantic claim.
