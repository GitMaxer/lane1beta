# V59 — masked scalar Kronecker pair recognition vs vector retrieval

02:30–02:32 UTC. [Hartl et al. 2026 Eq.3 and Appendix A3](https://arxiv.org/html/2610.26834v1)
distinguishes scalar pair recognition from full vector retrieval.
For actual native bipolar k,v, masked pair feature A=vkᵀ with
diagonal zero; score=<W,A>/N. Project scalar score toward
target (1 observed,0 explicitly obsolete) along A with Newton
normalization ||A||²=N(N-1), native box. No extra learned
matrix within this comparator. Unlike delta, value direction
known at verification, not reconstructing target. Catalogue
of actual observed targets is external to matrix and counted
in interpretation; no new native knowledge or live release.
Positive-only, same-dose repeat control, explicit observed
predecessor erase arm; erase and repeat only when actual
recorded prior target differs, never guessed. Native pair
writer called by all arms; candidate association matrix only.
Fresh source actual native DG/CA3 observations, same V57
24 keys twice then8 conflicting observed targets twice.

At 8 flipped key bits, n96 each regime:
|regime/arm|catalogue value-rank right|actual native vector exact|new score > old /32|
|---|---:|---:|---:|
|independent native|77|1|15|
|independent delta|80|27|29|
|independent Kron positive|75|5|5|
|independent Kron erase|80|10|32|
|correlated native|70|0|19|
|correlated delta|82|22|31|
|correlated Kron positive|74|1|11|
|correlated Kron erase|82|8|32|

Matched repeat equals positive-only; actual erase
achieves64/64 revised pair-score preference vs16/64
positive-only and60/64 delta. Native exact vector recall
worse than delta, as expected from different objective.
Target catalogue has code collisions (71/96 and67/96
unique target identity); value ranking does not establish
episode ID. Score distributions and novel-key max candidate
scores saved, no acceptance threshold tuned in this panel.
Two focused tests; next V60 calibrate proposed-pair verifier
on V59 only and evaluate fresh native owners, including
obsolete and unstored negatives. No default activation.

Actual counters: actual_source_ticks=1152, native_pair_calls=2560, native_retrieval_calls=120, erase_calls=64, matched_repeat_calls=64.
