# Y220 — opportunity-aware plasticity

## Observed motivation (read-only archive aggregation)

Y195 failed native efficacy (49→47/72 exact held), despite zero protected ONSET floor losses. The first changed 3803 ONSET had exactly matched prior state; the predeclared lost source would have crossed to +0.050306 in the stock direction but reached −0.137733 under scalar cap. Y214 already improves teacher dot, but its same-state clone still gives −0.137733190 on this source; maximization of teacher alignment alone is therefore insufficient. This is a diagnostic on existing qualified trajectories, not a held-derived training objective.

Independent aggregation of existing Y192 and Y214 actual JSON, all 46 ONSET states across both seeds and stock/sorted trajectories; align by seed, arm, exact lesson ID, source index. For rows with prior margin m<=0 and actual original margin n>m+1e-5, define attainable-reference target t=min(0.01,n), deficit D=max(0,t−margin). There are 719 such row-event opportunities; counts are not independent facts. On 13 constrained states, 123 scalar deficits exceed 1e-5. Sum deficit over all opportunities: 3.989787342 scalar → 2.985745672 Y214 (25.17% lower), 94 rows improve by >1e-5. Actual local negative-to-positive transitions: original 58, scalar 47, Y214 52, zero scalar→Y214 positive losses. Per cohort (original/scalar/Y214 crossings): 3803 stock 18/13/14, 3803 sorted 15/11/13, 3809 stock 8/8/8, 3809 sorted 17/15/17. No alternate complete generation is established. The exact source-specific failure at wave7-7 train-1-5-giver-0 remains.

## Research basis

* [GEM, NeurIPS 2017](https://proceedings.neurips.cc/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html): constrained directions can permit positive transfer, rather than only reduce forgetting.
* [Orthogonal Gradient Descent, AISTATS 2020](https://proceedings.mlr.press/v108/farajtabar20a.html): protect prior outputs in the update subspace, a useful contrast with scalar inhibition.
* [CAGrad, NeurIPS 2021](https://papers.neurips.cc/paper_files/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html): balance local improvements with a main objective.
* [Nash-MTL, ICML 2022](https://proceedings.mlr.press/v162/navon22a.html): conflicting objectives can negotiate a direction, not merely delete gradients.
* [FAMO, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b2fe1ee8d936ac08dd26f2ff58986c8f-Abstract-Conference.html): avoid costly per-task gradient manipulation through adaptive weighting.
These papers motivate the question, not native Ziwago evidence or imported optimizer behavior.

## Preregistered next candidate

Native rank-one writer remains W'=W+g*z*e^T, original observed input x, error e, gain g, frozen current authorized source features Q. For each trained target y_i the exact all-rival margin is

m_i(z) = min_{j!=y_i} [S_iy_i−S_ij + g*(e_y_i−e_j)*(Q_i·z)].

It is concave piecewise-linear. Keep ||z||<=||x|| and protected recovered floors; preserve all directly certified Y219 source margins within the original 3e-5 numerical tolerance. Select opportunities only from actual current source rows with m_i(0)<=0, m_i(x)>m_i(0)+1e-5 and target min(.01,m_i(x)) above incumbent by >1e-5. No held cases, labels or future read enter selection.

Introduce bounded gain variables s_i >= 0, capped by t_i−m_i(z_ref). Maximize sum(s_i), subject to m_i(z)>=m_i(z_ref)+s_i; all-rival constraints and the existing certified source floors remain. Solve in observed row/teacher span; represent as linear halfspaces plus norm ball. Use cutting planes on active rivals only for optimization; independently recheck *every* original rival and actual represented FP32 cloned W. If convergence or certificate fails, retain original Y219. Primary: teacher dot no less than Y219 within numeric tolerance; secondary explicitly separate diagnostic relaxing to scalar alignment lower bound, never label it dominance over Y219. Keep full-radius shortcut. Report source deficits, 0→positive transitions, positive crossings, own teacher alignment, full component cost, and matched raw archive/clone receipts. Test all original 46 archived ONSETs, then independent 24 actual Y195 ONSET states if feasible; no claim of native free speech without new registered full-cycle tests. A new live trial only if justified; STOP must be separately audited for lost recoveries. Shared Wave12 wider-binding/phase factorial is independent research on multidimensional and will not be duplicated.

Status: preregistered read-only comparison. New proposal has not yet been implemented or executed; no native deployment.
