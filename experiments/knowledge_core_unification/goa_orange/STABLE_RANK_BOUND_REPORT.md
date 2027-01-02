# CSA17 — independently verified convex-mixture upper obstruction

## Mathematical certificate

For each whole-witness-group fold, let A_j be its support matrix in
base target coordinates (CSA16). If a k-dimensional coefficient
subspace V passes \(V^TA_jV\succeq\tau I\) for every j, it must pass
the same inequality for **every convex mixture**
\(M(w)=\sum_jw_jA_j\), \(w_j\ge0,\sum_jw_j=1\).
By Courant–Fischer, the number of mixture eigenvalues ≥τ is a
global upper bound on k. This bound can be strictly tighter than
the prior minimum individual-fold eigenvalue count.

Certificate contains exact nonnegative rational simplex counts
(canonical integer vector divided by its sum), input digest,
declared threshold/margin, independently recomputed mixture
eigenvalues, orthonormal obstructed tail W and a conservative
Rayleigh bound strictly below τ. In verification take the
Gershgorin upper of WᵀMW divided by the Gram Gershgorin lower of
WᵀW, enforce explicit numerical margin. If tail dimension is r−u,
any k>u subspace intersects this tail nontrivially; stable support
≥τ there contradicts tail support <τ. Therefore upper u follows
without trusting solver convergence or chosen search path. Exact
rational weights and deterministic numeric recomputation tested;
floating eigensystem and conservative margin are not claimed
as a directed-rounding interval proof.

Search deterministic vertices, uniform mixture, bounded rational
pairs and simplex descent on the relevant k-th eigenvalue.
The descent is only a way to **find** a verifiable witness, not a
claim of global optimizer. Stop as soon as independently verified
upper equals the already certified FIT lower rank. Never infer
infeasible merely because search failed. Do not equate any rank
bound with predictive truth or source validity.

## Empirical proof closure

341/341 verified rank upper certificates:
- HAPT 144 FIT families, all already maximally stable by CSA16.
  Mixture also verifies all; one previous analytic rank-zero case
  requires pair mixture rather than individual bound.
- WISDM 156 FIT families: prior rank proven110/156, **now148/156**.
  Previous 46 unresolved local rank2 vs upper3: **38/46 closed**
  (34 rational pair witnesses, four simplex descent), eight exact
  unresolved one-rank gaps remain.
- 41 actual controlled HKB admitted chart fixtures: all exact
  verified, prior rank already proven; no HKB source mutation.
  Fixture support digest recorded for scope audit, numeric proof
  is not HKB authority and never substitutes source revalidation.

Same pinned source archives and FIT participant assignments as
CSA16; recomputed lower rank and old upper from these actual FIT
rowspaces exactly agree with prior evidence. No CAL/HELD data enter
bound search. The new upper does not change any already selected
subspace or projected CAL/HELD result. It solely closes a mathematical
uncertainty about maximal feasible rank.

### Search cost and early stop

Full 341 benchmark uses complete bounded search for auditable
comparison. Median among 46 difficult WISDM local rank gaps:
49.18ms search,1.39ms independent verification. Paired same-run
alternating order on all46 difficult cases, exact same verified final
upper bounds:
- exhaustive candidate count26,631 → early8,861 (−66.7%).
- median search51.44 →10.32ms; aggregate2.36×.
- closed38:21,633 →3,863 candidates, median48.04→9.05ms,
  aggregate3.43×.
- unresolved8:4,998 candidates both, no material early exit benefit.
Different valid rational witnesses may certify the same rank.

### Explicit relaxation limitation

Three equally spaced line rowspaces in 2D with τ=.4: the exact
CSA16 angular envelope proves no stable rank1, but every convex
mixture has trace1 and max eigenvalue≥.5, so mixture upper remains1.
Keep the stronger analytic proof, never claim the relaxation solves
all stable-subspace feasibility problems. The eight real unresolved
cases are similarly reported as unresolved; no invented directions.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_stable_rank_bound  --hapt /path/hapt.zip --descriptors /path/atlas-descriptors.json  --prior experiments/knowledge_core_unification/goa_orange/stable_subspace_results.json.xz
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_stable_rank_bound_early  --descriptors /path/atlas-descriptors.json  --prior experiments/knowledge_core_unification/goa_orange/stable_subspace_results.json.xz
```

All rational witnesses, eigenvalues, tail coefficients, verified
bounds and timings in accompanying result files. Five tests include
uniform/pair tightening, true relaxation gap, altered weights,
eigenvalues, threshold, tail, wrong input, immutability and random
known-feasible rank controls. No production HKB/native change.
