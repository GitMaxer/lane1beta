# Weighted relaxed structural interval: independent upper certificate

**Proof.** Each independently verified true-twin quotient color class is an independent set in the positive graph. With capacities m sorted descending, choose r groups with nonzero counts, class total T, global permitted unknown deficit A. Every selected group requires T−x_i≤A. For r=1 choose m_1; r≥2 requires T≤min(prefix_r,A+m_r, floor(rA/(r−1))) and T≥r. This is exact for the isolated class with hard conflicts ignored: choose top r, each count lower bound max(1,T−A) fits, and integer allocation exists from r×lower through prefix. Summing classes plus uncovered capacity relaxes inter-class and hard constraints only for an upper bound. K3 uses A=2; QC2/3 uses A(S)=floor((S−1)/3), nondecreasing. Previous upper U gives A(U), so repeated completed U'=min(U, sum of class upper bounds) remains sound, stopping at budget or fixed point. Independent audit traverses class members in reverse, sorts capacities ascending and uses alternate integer arithmetic A+A//(r−1). Lower is separately reconstructed and audited with actual graph hard/deficit and missing pairs. Equality alone warrants independent combinatorial optimum, never HKB truth. Query-local current full-view and expanded quotient parity, final owner/version pin mandatory.

Four tests green: exhaustive integer local capacity, small positive graphs/caps and cutoffs, tampered classes/trace/multiword and QC multi-step, 80 actual HKB maps with small brute oracle. Frozen 8400 matched rows (200 actual maps/criterion across 2 seeds × 5 sizes ×20 families). Independent traversal rerun byte-identical raw benchmark. Refusal gap=n; baseline upper=n (solver-complete alone not independent optimum evidence). All work total logical units; table incremental after common current view+graph (same across modes).

|Criterion/cap factor|weighted verified/200|weighted L sum|weighted gap sum|weighted equality|weighted work|strongest prior gap / equality / L|
|---|---:|---:|---:|---:|---:|---|
|k3 200|161|1714|6270|16|1.697M|5220/24/4220 (strict clique lower)|
|k3 1000|200|4289|945|98|4.194M|5007/29/4433 (old count)|
|k3 5000|200|4489|745|102|9.248M|4910/29/4530 (old count)|
|QC 200|161|1691|7266|7|1.700M|5220/24/4220 (strict clique lower)|
|QC 1000|200|4412|2967|86|4.230M|4879/37/4561 (old count)|
|QC 5000|200|4595|2784|90|9.069M|4775/37/4665 (active min count)|

Gap reduction k3 mid/high 81.1%/84.8%; QC mid/high 39.2%/41.7%. Lower quality drops slightly under same total: k3 −144/−41, QC −149/−70. Low caps fail due mandatory quotient parity + split budget, cheap strict clique lower wins. Strong generic/pruned controls and raw records retained; no claim of empirical independence, native reasoning, truth or performance acceleration. Candidate for opt-in audit interval where independently narrowed gap matters; default-off, low-cap not qualified.
