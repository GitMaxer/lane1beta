# P229 — Specialised tri-rail integer streaming kernel

Pinned Wave16, actual native BPE source capture with no physical ticks. Two independent seeds, D256/D512, 256 installed names (9,437,184 dual-path factor hypothesis scores per query). Same codebook, integer raw top-two and qualification in all paths. Fixed-width C kernels unroll popcount operations, sharing geometry while preserving both rail decisions. P200 independent streaming and P226 shared generic are the strong baselines.

| seed | D | independent ms | generic ms | specialized ms | speedup vs independent | vs generic |
|---:|---:|---:|---:|---:|---:|---:|
| 11479 | 256 | 36.361 | 48.602 | 22.917 | 1.59× | 2.12× |
| 11479 | 512 | 74.318 | 73.688 | 34.409 | 2.16× | 2.14× |
| 11483 | 256 | 61.070 | 55.614 | 22.407 | 2.73× | 2.48× |
| 11483 | 512 | 49.394 | 52.889 | 29.726 | 1.66× | 1.78× |

Gate **PASS** on both seeds and widths. 1,152/1,152 exact raw dual top-two and qualified decisions per alternative (2,304 comparator parity checks), 864 correct/288 refused/0 wrong across seed/width conditions. 33.3% codebook array storage saved vs independent dual streams (18,688 vs 28,032 B at D256; 37,376 vs 56,064 B at D512). Timings are per-query medians from a concurrently loaded CPU, not isolated throughput, RSS, energy, or GPU measurements. No factual readout authority, physical ticks, or default promotion. Native-installed source confirmation still required. P231 seeks an exact early certificate; compare against this faster kernel, not old scalar search.

Focused raw equality test: 1 passed. Reproduce using native.py and official asset hashes in RESULTS.json.
