# Y245 · Exact source-deletion sensitivity of composed mutable relations

**Scope:** Wave16 `635879821aae99caf09a74582ff2cbde66fcccaf`, actual shared residual `Memory` and frozen Θ, synthetic independently generated witnesses, detached diagnostic. No native execution, knowledge deletion or certificate issuance.

## Mechanism
For a current ridge certificate with G=AᵀA+λI, R=G⁻¹AᵀB, removal of one actual witness (a,b) gives
R₋ = R − (G⁻¹a)(b−aᵀR)/(1−aᵀG⁻¹a).
This is an exact finite deletion in this restricted linear model, not an infinitesimal influence approximation. Source identities are the current canonical event pins. For an ordered recurrent path, propagate each counterfactual through every occurrence of its role; the full finite change automatically includes repeated-role interaction. The reported scalar is the physical L2 difference of final spans, not an answer, admission probability, factual confidence, or instruction to revoke the source. Minimum support and rank are checked before scoring; actual mutation invalidates the plan and the real owner still requires fresh validation.

Motivation: Koh & Liang, [Understanding Black-box Predictions via Influence Functions](https://proceedings.mlr.press/v70/koh17a.html), and Basu et al., [On Second-Order Group Influence Functions](https://proceedings.mlr.press/v119/basu20b.html). Their general nonlinear approximations motivate attribution; our exact calculation relies on the narrower ridge form.

## Verification
- 18 panels: 3 fresh seeds × 256/512D × 32/128/384 witnesses per role, fixed rank 8, 12 new query vectors, eight-hop path; 78,336 source-query comparisons.
- Maximum absolute discrepancy vs independently projected direct leave-one-source-out ridge solves: 2.48e−15. No held targets used to compute sensitivity. Tests include 16-hop repeated roles, stale source revocation, altered plan refusal and insufficient remaining support.
- Strong reference projects each witness once and then forms the omitted-source Gram and solves it directly; not a repeated projection strawman.
- Median warm component speedups at 32/128/384 per role: 5.59×/8.98×/12.19×. Including compile: 1.34×/1.73×/1.98×. Measured on this CPU, not entire organism.
- Plan stores one r×r candidate matrix per source: 32,768/131,072/393,216 numeric bytes. Y246 investigates factorization.
- Ground truth of the original queries is deliberately irrelevant to the attribution. This detects dependency, not source authenticity; coherent misinformation can still create misleading M. No automatic knowledge removal or live policy.

Reproduce: `OPENBLAS_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.yellow.y245.test_influence`; `python -m experiments.knowledge_core_unification.yellow.y245.benchmark /tmp/y245.json`. Raw measured panels: [results.json](results.json).
