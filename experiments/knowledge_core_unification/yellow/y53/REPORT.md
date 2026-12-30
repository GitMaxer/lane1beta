# Y53: full-vocabulary rank-two rehearsal screening
At each balanced greedy dose, for source probe i and candidate j, the
hypothetical update is D_ijk = a_ij e_j0k + b_ij e_j1k (actual previous
ONSET and STOP local credit). Keep all 50,257 columns, not just known
source targets/EOS. For unlisted rivals, bound max(S_i+D_ij) above by
max(S_i) + sign-selected extrema of a*e0 and b*e1; below by evaluating
D at the actual baseline highest unlisted rival. Explicit shortlist
rival max joins both bounds. Utility is monotone in margins. Only
exclude a candidate whose upper utility is below the best lower
utility (conservative FP64 slack); exact full scoring for every
potential winner, lexicographic ties preserved. Apply selected delta
to all columns. No n×n×vocabulary materialized delta.

Detached test: two actual historical Y36 owner prefixes, seeds3719/3733;
36 independently qualified source ONSET score vectors, actual position
features, actual local CE error SHA joins and actual native gain per
owner. These are historical score vectors at different training times,
NOT a common-time current W snapshot. No held outcomes are consumed.
The frozen utility comparison is therefore an algorithmic stress test,
not a new live learning result.

| Seed | Candidate evaluations (exhaustive) | Screened | Exact remainder | Full choices vs reference | Shortlist overlap | Isolated measured speed |
|---|---:|---:|---:|---:|---:|---:|
|3719|78|66|12|12/12|12/12|1.21×|
|3733|78|66|12|12/12|12/12|1.92×|

Independent blockwise FP64 full-vocabulary oracle uses separate
dot products, rival maxima and utility, 156 candidate scans, all
24 ordered choices exact, final margin max absolute delta1.78e-15.
Screening excludes 132/156 (84.62%) full candidate evaluations, not
84.62% whole-system time. Timing is single paired run; not a stable
whole-organism speed. 3 tests: signed random controls, separable
and tied cases, invalid target inventory. No native default.
The old target shortlist selected exactly the same members on this
historical panel; order may differ, no evidence of improved semantic
acquisition. Next apply prospectively to a genuine common-time native
W snapshot with fresh same-seed full/shortlist arms.
