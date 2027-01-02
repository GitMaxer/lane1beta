# G68 — early mixed-pair proposal: negative optimization
External G66 held data and same cap, same family prerequisites, same pair
order, exact strict decisions in both modes (1481 and 1408 outside; 2 and
0 inside), zero false strict decisions. The derivative-directed fast mode
adds five cheap proposal attempts, early verified positives and unchanged
bounded scalar fallback; it was useful in a focused synthetic test.
But real unresolved cases dominate: 41,218→50,164 and 53,212→64,988
proposal evaluations, CPU 11.67→13.77s and 15.58→18.24s. No default,
no source-read or latency gain, and do not promote this heuristic.
Baseline pair remains the better held implementation. Keep diagnostic
path as a negative experimental comparison, not runtime activation.
