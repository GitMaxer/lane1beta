# G139 — source-blind four-child lookahead negative

1,296 matched actual WISDM G113 locked HELD local read results (72 queries ×3 calibrated modes ×2 caps ×3 policies), all exact complete numeric sets enclosed, 6/6 focused/regression tests incl source-blind first chosen slots despite different unread values. Same round width8, shortlist16 and equal source bit cap. Only decoded current prefix intervals and legal four child hypotheses enter priority; the uniform hypothetical heuristic is not actual hidden source probability.

| policy | cap | ordinary / every-round / every-2 convergence (out72) | mean source bits | median ms |
|---|---:|---|---|---|
| rank |4|31/28/31|450/456.44/452.22|231.64/2745.25/1504.70|
| rank |8|72/72/72|549.78/568.22/557.33|230.92/3055.66/1811.26|
| gap |4|31/30/31|527.33/531.56/528.22|259.77/2744.07/1481.30|
| gap |8|71/71/71|645.17/650.08/648.08|321.96/3363.25/1829.66|
| normalized gap |4|12/12/12|559.33/558.89/558.44|431.17/10489.06/4933.64|
| normalized gap |8|67/66/67|809.78/820.22/808.89|599.18/16427.60/8741.56|

Hypothetical bound/lift evals ~1.8–3.3k per query every round, ~0.9–1.6k every second round. No useful convergence gain, mostly increased bits and much worse CPU, no implementation default. Cheap G140 exact rank boundary influence yields smaller bounded improvement without speculative child evaluation. Hypothetical child decisions never become facts; no actual HKB/native claim.
