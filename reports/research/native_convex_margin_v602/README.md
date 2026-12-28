# V602 — Certified global observed-row margin obstruction (even after identity recovery)
Two independent actual consistent-trained seeds 6021,6023. Ten real IUPAC stores/95 learning ticks each, each with 26 actual eventful teacher feature rows of dimension 516, rank 26, no exact conflicts. Training feature archives exactly validated with W anchor and actual receipts. 50,257-token full inventory; only 8 observed target columns mutable, other 50,249 bitwise preserved. Original per-column norm fixed.

## Mathematical change
For $X=U\Sigma V^T$, any supported weight decomposes into $w=V_r a+b$, where $b$ is orthogonal to the span of $V_r$. All observed logits depend only on $a$. If rank is below feature dimension, a column sphere of radius $r$ becomes the convex ball $\|a\|_2\leq r$: any feasible $a$ can be completed in the null space to exactly the source norm. Optimize uniform margin $\gamma$ with all supported competitor constraints and exact max fixed competitor per row. Independently validate a global dual upper bound for any normalized nonnegative row-constraint multipliers $\alpha$: $\gamma\leq\sum_j r_j\|\sum_i\alpha_i g_{ij}\|_2-\alpha^Tc$. The dual is evaluated in the original full 516-D space; measured float32 completion is the lower bound. Numerical slack accounts for dtype/norm tolerance. No optimizer convergence claim substitutes for the certified interval.

|Seed|Minimum margin source|Primal lower|Global upper|Gap|Correct / 12 free cases|
|---|---:|---:|---:|---:|---:|
|6021|-3.857707|-0.3677135|-0.3677095|0.00000401|0|
|6023|-3.827161|-0.1364667|-0.1364627|0.00000402|1|

Thus positive uniform observed training margin is impossible under the declared fixed-column/norm constraints on both seeds, independently of gradient tuning. This is a finite observed-row result, not a model-wide impossibility. Raw stock generated EOS on all 24 free cases; candidate 6021 remained EOS all 12 and candidate 6023 emitted nonempty all 12, only one correct (Lv for 116 on one formulation, not other). Other outputs often collapse by wording. No reliable knowledge acquisition or retention; no release.

48 actual free generations/288 physical generation ticks and 52 eventful features/324 physical capture ticks (includes discarded scouts), 20 stores/190 actual training ticks. Exact stock anchor/non-W restored. Current main 66bd740a detached overlay: 286 selected expanded tests including three solver unit tests. No production source edits; independent real experiments on research receiver. Next: test explicitly bounded radius expansion as a research control, independently of the fresh source-memory causal work.
