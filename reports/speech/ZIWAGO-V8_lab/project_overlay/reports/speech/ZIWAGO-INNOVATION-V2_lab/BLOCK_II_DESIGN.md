# Block II — Trust-budgeted local plasticity and protected observed memory

**Status: lab candidates only, v0.2 staging. No model authorization.** This block
uses the native SLL's sole vocabulary projector W. It does not create an alternate
logit source, change the output vocabulary per position, or learn from argmax.
The current frozen route of Block I remains frozen. Block II provides a separate
projector bridge and analytic upstream-credit references; the final protected
runner must explicitly select which parameters are writable.

## Why this matters

The night experiment showed that CE can decrease while useful output disappears:
ordinary updates selected punctuation in all 18 test positions on both seeds.
S024/025 further showed that weak content encoding cannot be solved solely by W.
We therefore seek stable adaptation **after** acquiring informative physical
features, not more W iterations to compensate for missing information.

## E. Trust-budgeted local W update (`lab/local_plasticity.py`)

For eventful frozen feature f and observed target y, existing SLL computes
logits l=f^T W, p=softmax(l), error e=onehot(y)-p. Native W update is
eta * task_modulation * outer(f,e). Other native learn side effects are not part
of this experiment. Define one symmetric positive-semidefinite feature metric M:

- native: M=I, matched-path control (not native fixed-rate magnitude).
- contrast: M=I-0.9 uu^T, u=unit(mean TRAIN f); common-mode attenuation.
- diag: positive inverse-square-root second moments, shrinkage floor relative to
  mean uncentered feature energy. No class dependence at inference.
- lowrank: top <=8 singular axes of uncentered TRAIN feature rows; eigenvalue
  lambda_i=s_i^2/n; M=I-U diag(lambda_i/(lambda_i+epsilon)) U^T.
- within: same low-rank metric fitted on f-mean(f | observed target). Aim is to
  suppress within-target variation rather than removing all common information.
  This is a supervised TRAIN statistic, not an autonomous biological estimate.
  It was **not** a winner in the archive audit.

Optional protected anchor basis A has orthonormal columns. Q=I-AA^T, P=Q M Q.
The update direction is g=P f, and

    delta = min(budget, logit_cap / ||f||)
    W' = W + delta * outer(g/||g||, e/||e||).

Use budget=.02, logit_cap=.05 in this pilot. Because f^T P f>=0, the correct
class logit increases relative to every competitor for a nonzero feasible
update in exact arithmetic. Current logit-vector L2 change <= logit_cap and
Frobenius update length <= budget. This is a per-example result, **not** a
guarantee of decreased held-out loss, free generation, or retention. The
caller uses the same fixed budget and sample order across matched arms. Never
normalize a vanishing direction; eventless/no feasible direction is skipped
and unused path is not redistributed. The unmodified fixed-eta=.1 comparator
is descriptive only (different weight path).

P need not be materialized: O(d(r+a+1)) state and matvec, rank r<=8, anchor
rank a<=16, d=516 in lab. Dense outer W update remains O(d*V) for V vocabulary
size, and dense exact softmax remains O(V). This is not a full-vocabulary
scaling solution. Fit uses thin SVD of the small TRAIN matrix, not a d*d
covariance. No extra learned head or forward transform.

## F. Observed-memory consolidation (`local_plasticity.py`, `margin_guard.py`)

### F1. Hard subspace protection

For previously observed feature rows X_old, choose A spanning their row
space. Then X_old Q=0 and X_old deltaW=0. All their original logits stay
unchanged if W is the only changing matrix and features remain fixed. This is
exact for the full row-space basis; rank-truncation protects only that
subspace. No claim for unseen paraphrases, changed E/T/Z/R, modified feature
maps, physiology drift or new vocabulary. When new f lies in the protected
space, no update is feasible under this strict constraint. Do not bypass.

### F2. Positive-margin preservation

Rather than freezing all old logits, protect only old **observed** targets
with a strictly positive initial margin (>1e-10 against every competitor).
For anchor a with true label y_a, competitor k, record

    m_ak = x_a^T (W[:,y_a] - W[:,k]); floor_ak = 0.1*m_ak(initial).

For unit rank-one direction D=g_hat e_hat^T, let

    slope_ak = (x_a^T g_hat) * (e_hat[y_a]-e_hat[k]).

If slope<0, allowable step <= (m_ak-floor_ak)/(-slope_ak). Take the minimum
over anchors/competitors, budget and current-example logit cap; use 0.999
safety factor on the constraint. Re-evaluate the **actual rounded W** before
commit; reject unsafe steps. Never modify decoder logits or mask classes.
This preserves strictly correct anchor labels, not their complete logits.
Ties, wrong initial anchors and eventless rows are not protected; report them.
Default bounded bank <=64 in implementation. The current conservative
reference recomputes anchor logits, O(B*d*V) per check. The rank-one slope
itself costs O(B*d+B*V); a later incremental anchor-logit implementation
can exploit this with periodic full revalidation. In a larger organism protect a small meaningful observed bank,
not the entire history. Never use self-predictions as anchor truth. Full W
matrix copy/hash in bridge is reduced-lab only, not a scaling plan.

## Archive experiment: real S025 features, no new physics

`review/plasticity_audit.json`, `review/retention_summary.json`,
`review/margin_audit.json`, reproducible scripts in lab. S025 archive SHA
8ecc76d0e3b19cb12d8f5eb1cbcc4874bba029ae8758aa976a697ffea0537c9d.
Six actual capture configurations, 480 attempted token rows (445 eventful).
Two representations: native full span and block-I count sketch. Train 288
attempted, 261 eventful; heldout+reserved 192 attempted, 184 eventful.
12 arms per representation/configuration, 3 complete TRAIN-family folds plus
full TRAIN refit = 576 fit/CV operations. Ridge, fixed-rate cold native and ten
matched-path cold/warm variants. 20 epochs, deterministic per-epoch shuffle.
One common selection across six configurations per feature representation,
by TRAIN-family CV content positions then total accuracy then NLL. For span:
selected cold_contrast (33 CV content, 82 total). For count: ridge (31 CV
content, 86 total), best cold arm cold_contrast. No choice from heldout/reserved.
Both development splits were previously inspected, NOT fresh independent test.

Development combined (correct / 192 attempted, eventless never counted
correct; NLL conditional on eventful):

| Arm | Span correct | Span content pos0+1 | Count correct | Count content |
|---|---:|---:|---:|---:|
| ridge | 66 | 27 | 71 | 25 |
| cold native matched | 60 | 15 | 54 | 5 |
| cold contrast | 58 | 26 | 54 | 16 |
| cold diagonal | 62 | 19 | 60 | 13 |
| cold lowrank | 59 | 23 | 61 | 14 |
| cold within | 61 | 12 | 54 | 3 |
| warm native | 63 | 21 | 62 | 11 |
| warm contrast | 63 | 28 | 61 | 19 |
| warm diagonal | 68 | 25 | 65 | 15 |
| warm lowrank | 65 | 26 | 65 | 17 |
| warm within | 63 | 20 | 61 | 10 |

All matched full-training arms used the same path per configuration (16.4–18.8,
mean 17.4). Fixed eta=.1 cold path ~68, not matched. No candidate selected for
deployment, no free-run evaluation here. The train-selected span cold contrast
improved content vs matched cold native on these development rows but not total
correct and did not outperform ridge. Lowrank/within do not show consistent
advantage. Do not tune against these rows again as if untouched.

### Sequential observed-family adaptation

Old family=first train template family, 16 attempted rows per configuration;
new families=remaining two train families, 32 attempted rows. Ridge on old only;
then ten epochs of new-only local W updates. Six configurations per
representation, hence old 96/new 192 attempted. These are training-family
retention/acquisition diagnostics, not generalization or a new language skill.

| Feature / direction / protection | Old correct | New correct | Lost old-correct IDs | Max old-logit drift |
|---|---:|---:|---:|---:|
| Span before | 80 | 43 | 0 | 0 |
| Span native no protection | 75 | 75 | 10 | .5352 |
| Span native rank4 | 78 | 74 | 5 | .2294 |
| Span native full basis <=16 | 80 | 70 | 0 | 2.60e-16 |
| Span native margin guard | 82 | 68 | 2 (ties not protected) | .4612 |
| Count before | 72 | 63 | 0 | 0 |
| Count native no protection | 69 | 99 | 5 | .5413 |
| Count native rank4 | 72 | 91 | 1 | .4488 |
| Count native full basis <=16 | 72 | 93 | 0 | 6.88e-16 |
| Count native margin guard | 73 | 96 | 1 (ties not protected) | .5437 |
| Count within full basis <=16 | 72 | 97 | 0 | 9.51e-16 |
| Count within margin guard | 73 | 96 | 1 (ties not protected) | .4699 |

All strict-positive protected anchors retained their target margins (span 78,
count 70). Some baseline top-1 ties changed: not claimed protected. Full span
basis skipped 60/1690 updates, full count basis skipped 590/1690; both used
smaller actual path than unrestricted. Margin guard native skipped 58 span and
3 count updates; many others were partially capped (313 and 78 limited steps).
Within margin guard skipped 45 span and 5 count. Report path and constraints;
this is not matched actual path when protection reduces updates. The principal
engineering result is explicit memory/learning tradeoff, not a claim of
superior language quality or autonomous continual learning.

## G. Exact native feature adjoint and sparse causal edge trace

`causal_credit.py`: for gated physical rows H, adaptive pooling A_t (4 bins),
B=A_t H, V=B E, Z=V T, z=flatten(Z), y=z/||z||, f=[y,mean(abs(B),dim=1)/4].
Given feature credit c=W e, the exact nondegenerate pattern adjoint is

    g_z=(c_pattern-y(y^T c_pattern))/||z||.

Then g_V=g_Z T^T; g_B=g_V E^T+c_rate*sign(B)/(4*population_width);
physical g_H=A_t^T g_B times original source-event mask. E gradient B^T g_V,
T gradient V^T g_Z. Repeated adaptive bins use exact overlapping intervals.
No extra /4 temporal-credit denominator (native Mesh.learn owns it).
At zero/tiny latent norm, fail closed for exact policy (including rate part);
this is conservative, not an exact derivative of the rate block at degeneracy.
Bounded variant denominator max(norm,floor) is intentionally non-exact. No
hybrid/raster feature adjoint is claimed. On all 480 actual S025 spans,
max native-feature reconstruction error 1.312e-7; 35 eventless skipped. On 24
chronologically selected eventful spans (first per position per capture), 72
float64 central-difference directional checks H/E/T: max abs error 4.660e-11.
This is not a new SLL.learn or apical/mesh runtime test. It extends previous
S008R math, not a claim the old exact VJP was new.

`causal_edges.py`: generalized earlier S014/S010 destination-diagonal traces
with time-varying actual qualified zone gain g_{k,t}, actual retention rho_t,
fixed alpha=.15 (unless specified for a separate experiment). Let a_j be
interior clamp mask, D_j recurrent winner, M_kj zonal winner. Then

    eZ_kij(t)=a_j [D_j*rho_t*(1-alpha+alpha*R_jj)*eZ_kij(t-1)
                    +M_kj*g_kt*s_ki(t)]
    eR_ij(t)=a_j*D_j*rho_t*[(1-alpha+alpha*R_jj)*eR_ij(t-1)
                            +alpha*h_i(t-1)].

Accumulate e*c_t at sparse destinations only on declared eligible learning
ticks; optional nonnegative modulation is separate from objective gradient.
No w factor in direct derivative, structural zero edges stay masked. Initial
h0 treated as fixed; trace starts at zero at span boundary. Recompute and
check every forward branch using actual supplied gains, do not infer missing
gates from spikes. Tie/clamp boundaries are piecewise branch conventions, not
a smooth exact derivative. Exact on fixed diagonal recurrent graph; omitted
cross-population paths make general case approximate. O(Zedges+Redges) trace
storage and work per tick, no dense history Jacobian. Active-row tangent helper
is not finite constrained retraction or a weight update. Tested finite
differences on one synthetic diagonal graph with time-varying gates. Actual
S025 evidence lacks full Z/R topology and qualified multiplier per tick for
this validation; no real Mesh learning claim. Use native mesh credit as
control, capture true chemistry eligibility and versioned topology in future.

## H. Projector-only actual SLL bridge

`projector_bridge.Bridge` captures actual last_features/logits from the sole
existing SLL predictor. Caller supplies complete current span tick IDs, fresh
selected IDs, representation version. It checks full vocabulary mapping,
logits, current event gate and W digest; one pending prediction at a time.
Observation must be explicitly external/supervised, matched ID/version/weights;
caller is responsible for trustworthy observation provenance and actual frame
IDs. It applies optional anchor guard and writes only W under no_grad in a
protected child when the existing SLL learning gate is open. The caller must
leave frozen evaluation context and establish an explicitly authorized W-only
write boundary; the bridge does not override `learning_enabled`. No call to native learn; no change to encoders, apical state,
chemistry or eligibility. Eventless updates are not applied. The simple
pending/consumed memory is a staging interface, not durable ledger or atomic
beam/rollback. No live Torch bridge update was executed in architect runtime.
Do not use the historical feature-only view as native learn input.

## Final-run decision order

1. First use Block I to obtain a meaningful frozen representation on fresh
   prompt families, both seeds; equal physical cost controls and genuine free
   BPE. Do not repeatedly learn a representation that failed content capacity.
2. If justified, compare native fixed-rate, matched native, contrast and at
   most one additional metric selected by TRAIN CV on newly collected features.
   Compare warm/cold, same budget/order, first token, content, exact free run,
   eventless, NLL, margins, lost correct IDs. No position masks. Native learner
   is not called in projector-only arms. Verify actual bridge parity with
   NumPy once in disposable runtime before relying on it.
3. If meaningful acquisition, protect a prior observed family and compare
   unrestricted, full low-rank anchor basis and margin constraint. Track actual
   budget, skipped/capped steps, old/new free runs, ties, unseen holdout. Never
   represent preserved fixed logits as preservation of a changing organism.
4. Only later, after separate causal-credit contract, use exact native feature
   VJP and experimental sparse edge eligibility in isolated native-feature
   branches. Hybrid event features do not share that adjoint. Actual chemistry,
   plasticity mask, weight versions, rollback and old/new acquisition are
   mandatory. No deployment until a full route verifies benefits.
