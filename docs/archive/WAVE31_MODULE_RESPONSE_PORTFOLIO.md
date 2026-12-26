# Wave31 — modular knowledge-transfer portfolio and constrained geometry

Baseline `7a83444de87432a255976c8f5a8f0bf7ce8a1986`. Offline research and read-only inventory; no claim that a particular G3 slot contains the function suggested by its label. No GPU, state mutation or new live adapter. Current explicit checked native fixed-shape owners are cortex/<zone> FF/FB/REC slow weights, the two Mesh tensors and SLL projector. Other module systems must receive typed, separately verified adapters, not invented arbitrary installs.

## Distinguish number of entries, ideal constraint dimension and real function rank

The existing inventory reported dense tensor count and upper bound on eligible entries. Those are not independent degrees of freedom. New observational fields in `module_training_inventory`:
* Cortex slow: mutable coordinates with nonzero width bound; pinned/nonexistent edges excluded, zero-width interval has no free coordinate.
* Mesh fixed positive support and ideal unit-sum row: k supported edges give k−1 free coordinates (empty row or single edge gives zero). Count across observed actual rows, not dense array size.
* Decoder normalized nonzero column in D dimensions lies on S^(D−1); maximal-stratum dimension V(D−1). A zero column is a separate point stratum; the general adapter permits activation under its contract, which is not an infinitesimal tangent at zero.
* The normalization checks use finite tolerances. The figures describe **ideal equality-constraint geometry**, not a strict mathematical upper bound on the thickness of tolerant sets, or a measured functional response rank. `potential_shared_storage_groups` reports possible same-storage owners without serializing pointers; disjoint views on one storage are not proof of overlapping bytes. No change to native installation rule. Existing inventory claim `effective_degrees_of_freedom_measured=False` remains.

Actual tiny native 2×128 test fixture with 32 registered tokens (not G3): 99,968 dense entries, 55,115 eligible entries, 54,699 ideal constraint dimensions, four slots, no same-storage group. The two cortex slots 18,473 and 18,594 ideal mutable entries respectively; Mesh 1,536 entries→1,152 ideal dimensions; SLL 16,512 entries→16,480. Exact exported state hash before/after inventory matches. No inference from these numbers to native language ability. A 16-zone real organism must be inventoried separately with its actual learned masks and token mapping.

## Response portfolio: train modules together only when measured preservation permits

Use measured finite directional responses from the same paused, exact seed with fixed task/prefix/state and identical observation policy. Let columns of A be new-task response directions; P the responses on separately declared protected mastered cases; x coefficients of allowable native weight perturbations; w positive quadratic cost weights reflecting normalized physical perturbation cost (not automatically measured ticks or x). For subset of slots S solve the local model:

```
minimize ||A_S x - r||²
subject to P_S x = 0, ||diag(sqrt(w_S)) x||₂ <= R.
```

This is not native nonlinear optimization: finite response directions must be measured and sign/step stability verified, actual nonlinear combined interference evaluated. Whiten by D=diag(sqrt(w_S)), derive orthonormal nullspace N of P_S D^-1, set x=D^-1 N y. Then B=A_S D^-1 N and optimize `||B y−r||²` in ball `||y||<=R`. The SVD gives the min-norm unconstrained fit. If its norm exceeds R, use `y(λ)=V diag(s/(s²+λ)) Uᵀr`, λ≥0 found by bisection. Rank thresholds are predeclared, reference full response scale to avoid interpreting numerical projected zero as a direction. Independently re-score original untransformed P/A and cost; if numerical protected drift exceeds tolerance, reject. No interval-arithmetic guarantee, no native weight materialization. Up to 20 groups, ≤128 directions, subsets up to triples (≤2048); numeric inputs bounded/scaled. Selection based on declared fit rows only, any validation response reported separately, never used to choose portfolios.

Why compare combinations? Protection can induce **synergy**. Two biologically distinct modules may each change protected behavior if moved alone, while coordinated perturbations cancel protected first-order response. Greedy one-slot selection can miss all useful degrees even if the global model has ample capacity. Conversely joint response can be antagonistic; evaluate actual combined native perturbations, do not assume additivity beyond the measured local model.

### Exact synthetic demonstration

Rows new `[1,1,.2]`, protected `[1,-1,0]`, target=1, equal quadratic weights and budget R=1. Groups `cortex/0`, `mesh`, `decoder_sll`. Each of Cortex/Mesh individually is fully constrained and can improve **0**. Decoder-only reduces residual from 1 to .8. The joint Cortex+Mesh portfolio can hit target with `x=(.5,.5,0)`, weighted norm .70710678, protected residual 1.11e−16, fit residual 0 (FP64). On a separate hypothetical validation response `[.9,.8,.2]`, residual .15—training optimum does not imply perfect generalization. These are designed matrices, not G3 observations. 10/10 CPU tests (including actual tiny native inventory, rank-deficiency, independent KKT residual, budget and validation selection isolation).

Reproduce: `python -m tools.probes.module_response_portfolio --demo`; `pytest -q tests/test_wave31_module_response_portfolio.py`.

Methods informed by [trust-region least squares, Gould et al.](https://doi.org/10.1007/s10543-008-0206-8), [Orthogonal Gradient Descent](https://proceedings.mlr.press/v108/farajtabar20a.html), [Divide and Orthogonalize](https://proceedings.mlr.press/v286/shang25a.html), [Learning in the Null Space](https://proceedings.mlr.press/v328/pham26a.html), [MoCL](https://proceedings.mlr.press/v306/lai26d.html), and [subset selection/spectral conditions](https://arxiv.org/abs/1102.3975). The above small, paired response experiment is our mathematical diagnostic, not a result these papers established for SNN or Lane1.

## Modular training implications and scope

For independently addressed 16 zones, profile exact FF/FB/REC directional response by semantic family and physical exposure. Start with a sparse basis (e.g. 4–8 allowed low-rank directions/slot), baseline and paired signs, verify with half-amplitude, account for discrete spike branches rather than pretending derivatives. Choose measured combinations only, including decoder-only, Cortex+Mesh, joint and no-op as existing attribution arms. Retain per-zone norm/cost, protection from independently demonstrated prior competence, all-zone corridors and actual closed-loop sequence/event evidence. Pin the source/seed/state, vocabulary/role basis and explicit direction geometry; capture actual production route versus teacher forced distinct. Native held-out semantic content, stop behavior, physical cost, x and live retention are independent gates.

| Area | Next distinct experiment | Current adapter status |
|---|---|---|
| Syntax & lexical/role | paired active/passive, negation, role reversal, nested order; target/foil response perturbations | fixed cortex/SLL slot only; not role-basis adapter |
| Facts, episodic narrative | source-vintage/date and composition, causal state order, new filler/retention | cortex plus SLL; CA3 typed append compiler does not yet imply living install |
| Dialog, executive & mental state | sequential constraint recovery, clear unknown alternatives, context attribution and recipient binding | Cortex/Mesh/SLL only; not action/working-memory direct adapter |
| Memory, sleep & causality | exact provenance lifecycle, replay protection, dynamic recall and factual corrections | separate contract required |
| Sensory, actions, thalamus | measure actual causal actuator usage and task credit before introducing a homogeneous slot manifest | no verified new live slot; label as unsupported |
| Physiological regulation | physical load/gate/stability diagnostics from Wave30; do not train arbitrary chemistry state as knowledge | state dynamics, not knowledge-weight slot |

Do not treat eight profile labels repeated across 16 physical zones as proof of same specialization or interchangeable weights. Separate their actual coordinates, state, constraints and response. New modalities should use the existing typed manifest identity/learning rule/reintegration gate but only after explicit native ownership and forward consumer, write/rollback, physiology, and retention contracts are implemented.

### Exact protected bytes at handoff

The existing staged validator previously used numerical `torch.equal` on protected connected slow coordinates; a proposed `-0.0` over protected `+0.0` passed numerical equality despite distinct state SHA. A narrow byte comparison (same dtype, exact raw bytes) now rejects that change; actual mutable coordinates retain existing bounds and tolerance rules. Native vocabulary append also verifies the carried old columns with the existing raw-byte equality helper, not a numerical-only check. No change to a slot's allowed mutable geometry. New sign-bit regression plus existing audit suite: 19/19 CPU tests passed in this isolated combination. This is exact transfer integrity, not a generation result.

Independent numerical review: the diagnostic now rejects nonzero input scales or budgets below 1e-12 (exact zeros allowed), uses scaled norms and dimensionless secular multipliers, verifies radius with relative tolerance and always reports the feasible no-op baseline. Extremely tiny unscaled matrices otherwise allow norm underflow or an irrelevant absolute multiplier bracket. The solution is numerical within the retained SVD subspace; coefficients' diagonal costs are not a physical weight norm unless measured direction geometry justifies that metric. A rejected or weak sampled model is **not** an infeasibility certificate for the organism. Final dedicated portfolio/inventory integrity suite 12/12 CPU tests passed.
