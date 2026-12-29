# A7 independent nonlinear variable-cardinality prototype stress

24 fresh runs seeds281/283/293 × saturating/occluded nonlinear sensor family × balanced/new-heavy × stationary/nonstationary. 1184 labels/512D, fixed actual four-shot rare leaf support, separate unknown validation/test classes never trained, unknown can coexist with seen leaf in one facet. Parent co-membership conditional on another facet, grand conditional on total active observations. 4/4 deterministic tests, actual one thread83.366s peakRSS315524KiB. All train/validation/evidence/final heldout combinations disjoint. No hidden oracle labels or active facet at inference.

Actual cardinality totals across all training conditions: zero169620, one748188, two458448. A6 one-leaf-per-facet covariance is explicitly ineligible throughout. This experiment uses generalized pooled residual covariance from actual standardized multi-label co-correlations, class-conditioned effect, count shrink and sparse176 coefficients. Naive positive-negative class contrast with identical residual whitening is a matched control. Same common per-group threshold calibration including unknown-only observations; no forced top1/dictionary answer.

## Rare ability survives, overall dense still superior

Average over24, actual high-order and explicit rare:
| Model | High-order known facet AP | High-order leaf micro/macro F1 | High-order rare MRR / recall@2 / macro F1 | Explicit rare MRR / recall@2 / macro F1 |
|---|---:|---:|---:|---:|
| Dense | .785 | **.712/.721** | .026/.000/.000 | .026/.000/.000 |
| Generalized conditional | **.790** | .665/.643 | **.230/.220/.158** | **.240/.232/.192** |
| Naive contrast | .787 | .667/.646 | .217/.206/.146 | .223/.215/.176 |

Rare four-shot ranking advantage survives genuine independent nonlinear, variable-cardinality world; much weaker absolute outcome than A6 exclusive structured world. Explicit rare recall@2 by condition saturating .345–.440; occluded .056–.106; dense0 every condition. Naive conditional contrast mostly matches generalized overall micro and slight candidate gain in rare ranking; conditional correction costs substantial fit time. High-order margin AP above dense does not translate to thresholded overall membership F1. Rare test overall AP .747 generalized vs .718 dense, but overall F1 .639 vs .674. Old original micro .794 generalized vs .860 dense; shifted old .706 vs .816. Some occluded balanced cases improve (high-order .497 vs .416, nonstationary .440 vs .338), but new-heavy occluded cases worse (.626 vs .750, .550 vs .737). No universal improvement claim.

## Open set, hierarchy and false provenance

Unknown-only facet refusal .882 generalized, dense .887, naive .881. When known+unknown cooccur in one facet, actual known recall .672 vs dense .801; generalized false extra seen predictions per mixed facet .198 vs dense .142 (naive .183). Cannot identify whether a false positive specifically substitutes unknown; report only observed error. No forced one or unknown label prediction.

Confirmed directed parent containment from actual co-support and two disjoint witness observation cohorts (typed IDs plus exact sensor payload nonoverlap), all models same graph. In variable conditional hierarchy, high-order routed coarse F1 generalized .384 vs direct .557, dense .377/.589; HOLD routing replacement. Witness source groups/IDs are supplied fixture provenance, not authenticated natural independence. Actual distinct receipt pairs pass24/24; renamed exact copy refused24/24. Separate deterministic false-provenance control: genuine two contradictory streams do not license, both coherently corrupted label streams with distinct sensor bytes license. Same fixture reused across runs, not24 independent corruption findings. Neither hash distinctness nor agreement proves semantics.

## Cost and state

Stable old unsupervised basis bytes/IDs/coordinate prefix exact24/24. Actual generalized numeric inference payload3,904,256B vs dense4,859,136 (same A6 cap4,045,648), resident old+new local moment arrays12,607,488B plus affine stats6,964,488B, no hidden dense output matrix. Prediction mean median3 512-row high-order batch generalized8.19ms vs dense6.16/naive8.60; fit274.0ms vs dense16.60/naive70.87 (generalized includes local stats and sensor basis, naive reuses those, reported scope not a pure kernel comparison). No broad speed or quality dominance.

A6 rare prototype benefit replicates under assumption violation, but not broad membership/unknown mixed reliability. Generalized covariance correction modestly improves rare rank vs cheaper naive; no production promotion. Next legitimate mechanism may combine dense ordinary-label evidence with local fewshot prototype evidence based on actual per-label training support and held validation calibration, preserving independent multilabel and abstention; must use same total numeric budget and fresh prospective cohorts. Test whether hybrid benefits rare without degrading old/common/unknown; not simply switch classes on heldout result. No native/source/public changes.
