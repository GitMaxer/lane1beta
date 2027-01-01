# Y170 exact geometry order proxy does not explain large native gain
Each fixed subset: all518,400 alternating orders independently
enumerated, exact DP optimum at5,545 memoized states. Four raw/
centered objective comparisons. 3 focused tests PASS, ties stable,
no held labels or target-specific score in optimization.

| Actual subset / order | Native exact | Raw J percentile | Centered J percentile |
|---|---:|---:|---:|
| historical greedy |11|8.81%|7.03%|
| historical sorted |19|8.41%|6.81%|
| optimal slots |19|5.32%|5.52%|
| optimal sorted |20|8.25%|6.65%|

Higher is greater surrogate benefit, percentile across exact
same-set alternating schedules. Both raw and centered proxies
rank historical-sorted slightly below historical-greedy despite
+8 actual complete answers, and correctly order only the
small +1 optimal pair. The exact optimal surrogate scores
raw .51777/.51719, centered .53455/.53548 are unmeasured
physical trajectories. No reason to promote the proxy or
spend a native owner on it yet. The evidence supports physical
state/history-dependent order rather than static pairwise
source cosine alone. Retain the exact DP as detached reference.
