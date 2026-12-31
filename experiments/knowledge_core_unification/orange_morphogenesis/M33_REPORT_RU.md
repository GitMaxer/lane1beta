# M33 — local physical dendritic voltage credit: learned rich afferents
Base Wave16 6358798, Orange M32 f1f420e.
Prior spike-only credit M26/M29 ambiguous, stock M31 widened afferents random. M33 tests actual local branch voltage teaching: teacher is independent measured raw sensory observation entering actual native dendritic path, not class/token/decoder target or Mesh. Teacher has independent masked rich afferent coefficients, shared native topology and unchanged 64D prefix. Student updates only masked additional afferents via measured voltage discrepancy, local tanh diagonal eligibility; prior prefix, alpha/cascade fixed. No global output gradient. Literature motivation [dendritic learning review](https://arxiv.org/abs/2608.23251), [local branch credit](https://arxiv.org/abs/2607.03556), [dendritic balance](https://arxiv.org/abs/2010.12395); not reproduction.

Actual native 64D cue calibrated with source-local M30 learned 256/512D raw charts (.97/.88 collinear), 18 train (12 aliases +6 compositions), 18 held (12 distinct physical-learning aliases +6 new compositions), held same-cue M-only correction pairs. Independent raw sensor observation each teacher target. 12 epochs eta .005, amplitude12 and gain .75, separate fresh seeds 33101/256D,33111/512D × receivers33151/33171 × stock/centered. 41472 isolated cortical event ticks plus 9648 actual dendritic first ticks; no complete Flat or dialogue here. Equal-source flat, full Gram signed permutation fixed physical mask sham, and **recoding-aligned sham** with equally transformed physical mask and initial weights. Same learning budgets. Teacher local response only training.

Mean per panel held errors before→after:
|mode|branch voltage MSE both settings|stock spike Hamming|stock Mesh MSE|centered spike Hamming|centered Mesh MSE|
|---|---:|---:|---:|---:|---:|
|bound|10.211→.8340|.05212→.01648|.002280→.000715|.08049→.06441|.003502→.001635|
|flat|10.258→.8601|.05242→.01768|.002311→.000794|.08147→.06595|.003543→.001661|
|fixed sham|10.709→1.0346|.05715→.01958|.002844→.000973|.08820→.06782|.004009→.001800|
|aligned sham|10.211→.8340|.05212→.01648|.002280→.000715|.08049→.06441|.003502→.001635|

Bound stock contrast spike MSE .12257→.03578 and Mesh .005506→.001636; centered .16581→.13072 and .008300→.003424. All 8/8 panels improve all five metrics in each arm. Bound better than fixed sham branch2/4+2/4, spike/Mesh/contrast3/4+3/4. **Aligned sham reproduces held spike/Mesh metrics and branch voltage within 2.97e−7.** Advantage attributable to physical coordinate/wiring alignment, not inherent semantic superiority. Flat close; absolute effect supports measured local branch learning, not language/cognition. Stock held pairs actual teacher and learner distinct18/18 mean after; centered teacher16.75/18 learner16.25/18. Test1/1 checks equivariance and unchanged prefix/alpha, no Mesh read for learning. Next actual learned afferents graft experiment in physical Flat with immutable source and native stock prefix. No default activation.

JSON M33_BRANCH_CREDIT_RESULTS.json; run benchmark_branch_local_credit --assets --out.
