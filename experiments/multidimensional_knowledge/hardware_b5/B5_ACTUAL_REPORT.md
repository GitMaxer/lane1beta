# B5 actual Kaggle CPU/T4 scale benchmark

Private Kaggle version 1 (verified Tesla T4).
Source exact SHA fbce5ba1f975ed59cca359e25761fd825a8194b5b60d37d9960f3e57c22d301e. Private synthetic-only run, actual Tesla T4, 1,000,000 identities, one CPU thread, torch 2.11.0+cu130. Terminal COMPLETE_CPU_T4_SCALE. Output SHA 667c2501af5997614a967b57b594cb9273ab01d64c375d82a7e672043b0e2f9d.

## Warm resident timings (median of 3 actual repetitions)

| Dense arm | Batch | CPU ms | T4 ms | speedup | exact topK order differences |
|---|---:|---:|---:|---:|---:|
| raw | 1 | 73.585 | 20.263 | 3.63× | 0 |
| raw | 8 | 218.310 | 25.074 | 8.71× | 0 |
| raw | 64 | 1656.672 | 98.399 | 16.84× | 0 |
| raw | 256 | 17176.046 | 328.045 | 52.36× | 0 |
| learned | 1 | 87.843 | 22.341 | 3.93× | 0 |
| learned | 8 | 239.931 | 25.646 | 9.36× | 0 |
| learned | 64 | 1675.447 | 100.597 | 16.65× | 0 |
| learned | 256 | 17372.407 | 335.728 | 51.75× | 0 |

CPU/T4 same host FP32 matrix; deterministic stable numeric tie law. GPU resident speedup includes score+exact topK selection, excludes initial host→device and separately measured result transfer. One CPU thread only; no entire organism performance claim.
- raw: 384MB matrix, H2D 80.61ms; all query payload and 128 sampled rows bit exact.
- raw: 256,000,000 score entries, matched B256 correctness pass max delta 0.0, 256/256 winner same; top128 cap recall 0.8795, unbounded macro recall 0.3346, precision 0.6790, 12/256 wrong top1 against supplied synthetic truth.
- learned: 528MB matrix, H2D 114.47ms; all query payload and 128 sampled rows bit exact.
- learned: 256,000,000 score entries, matched B256 correctness pass max delta 0.0, 256/256 winner same; top128 cap recall 0.8771, unbounded macro recall 0.3386, precision 0.6758, 28/256 wrong top1 against supplied synthetic truth.

The separate B1/B8 warm panels did have nonzero common score differences (raw B1 1.19e-7, learned B1 5.96e-8, learned B8 2.38e-7), no ordered topK or winner flips. Deliberate near-tie independent micro-panel: exact ties and δ≥1e-7 0/24 CPU/T4 winner flips; δ1e-8 3/24 flips, CPU vs actual FP64 10/24 and T4 vs FP64 13/24. This confirms finite precision boundary can affect winner even when broad matched score matrix agrees, not a native physiological result.

## Factorized candidate index
Array payload 46.057MB, regular axially learned 5,796,668/6,000,000 accepted, 1 wrong. B256 returned 4,198,853 candidates, macro recall 0.7033, false candidates 1; median host lookup 178.95ms. Unlike dense fixed top128, returns all admitted candidates, so speed numbers are **not comparable as equal-output retrieval**. Unknown controls: OOV2/48 full accept producing14 unsupported candidates; mixed ambiguous6/48 full accept, 65,465 unsupported candidates. Do not equate candidate index with verified facts.

Actual source and output saved locally; no runtime changes.
