# GOA-Yellow — exact Bernoulli group-event risk certificate (complementary)

**Separate risk target; no native, model, HKB authority, or new experiment.** Original [Clopper–Pearson, Biometrika 1934](https://doi.org/10.1093/biomet/26.4.404) motivates exact inversion of a binomial tail. [Hoeffding 1963](https://doi.org/10.1080/01621459.1963.10500830) remains the basis for independent coverage and normalized work constraints of the prior mean-risk certificate.

## Exact target and assumptions

A group is a **whole independent owner panel** with all correlated cases and repeated cap/intervention queries inside it. Let A_g=1 if at least one case accepted; U_g=1 if any accepted case was unsafe. Let O_g=1 if at least one independently verified attainable opportunity (frozen comparator) exists; M_g=1 if any such verified opportunity was missed. Distinct target risks:
* P(U_g=1 | A_g=1): chance that an accepted group contains at least one unsafe accepted result.
* P(M_g=1 | O_g=1): chance that an opportunity-bearing group contains at least one missed **verified** opportunity.

This is stronger at the within-group event level (one failure suffices), **not equivalent to or necessarily a numerical upper bound on the previous group-mean query-fraction target**; relative panel size, coverage, eligible-group weighting can change estimand. Neither target licenses accepting an unverified result. Sampled unsafe positives hard-fail irrespective of confidence.

Policies, threshold grid, group sampling/design, exact comparator, source/evidence and objective fixed independently of GATE data. Whole groups must be iid from the declared target including panel size/composition and fixed within-group policy. Independence without identical distribution is not sufficient for the simple binomial claim. Groups with missing/no observed comparator proof are not automatically impossible: censored groups separately counted, and lower verified opportunity presence required. No claim about misses of unverified opportunities; prior pessimistic censor penalty is a *different* mean-risk constraint. Coverage floor and positive verified opportunity floor prevent vacuous zero-eligibility success; all cap/replay/cost checks are retained.

Under these conditions iid pairs (eligibility, failure), conditional on the actual random eligible count n, have Binomial(n,p_group_conditional) failure count k; n is the accepted-group count for unsafe, opportunity-bearing group count for miss; never use total queries or noneligible groups. Fixed-policy selection and no inter-group adapting are necessary. Under fixed family strata of different distributions, use separate stratum bounds or prospectively randomize iid mixture; no pooled exact-binomial guarantee from a fixed stratified panel.

For one-sided allocated level eta, define upper CP u via P_{p=u}(X<=k)=eta when k<n, else 1; n=0 uninformative 1. Invert monotone binomial lower tail with integer arithmetic and exact rational bisection on denominator 1,000,000, returning high grid endpoint. For zero failures, u=1−eta^(1/n) and ideal sufficient eligible groups n_min=min{n:(1−target)^n<=eta}; computed by exact integer power comparison. Independent unit tests cross-check binomial sums using combinations/Fraction, including exact boundary and zero denominator cases.

Allocate eta=delta/K, K=5*number fixed policies for the 2 exact Bernoulli bounds plus independent 3 Hoeffding constraints (owner-mean case acceptance, verified opportunity presence, paired all-in normalized work difference). Preserve separate hard caps and full panel replay. Same arithmetic preallocation may be extended to all externally predeclared strata/splits. **Do not choose after outcomes between this method and previous mean-risk method at same delta**; if both considered allocate family-level delta across them beforehand. Comparing retrospective examples below is not joint confidence. This gate binds a different estimand plan digest and requires external iid group-design and independent evidence callbacks. `execution_permitted=False`.

## Frozen GY27 original one-world panel

Same exact archive SHA 326ed849bb5518b2da955889d527970a31d193da8cf652e0f588fe92d56ca3d0, same prior panel digest, different estimand plan digest. 900 held queries ×8 caps; 7,200 paired cases, 72,000 diagnostic trial rows; all same held U16 author world 1000/1741; DEV1717 excluded. **One candidate held owner, iid sampling not established**. 9 predeclared static/fee combinations, 45 simultaneous conditions, illustrative delta .05 -> eta=1/900. With zero observed failures among one eligible owner, upper rounds UP to 0.998889 (not useful); cold nested variants each miss at least one verified opportunity => miss upper 1. All 9 policy rows report one accepted group, one opportunity-bearing group, one censored group; 0/9 arithmetic/pass/admission. No fresh row replay, no retrospective statistical assertion.

At ideal zero failures, alpha=.05 group-any unsafe requires **133 eligible groups**, beta=.10 group-any miss requires **65 eligible groups** for this allocation. Previous conservative owner-mean unsafe constraint needed 1,400 genuine groups with full coverage and zero errors; this is a completely different estimand and bound, not a way to silently reduce sample requirement for the same query-fraction risk. Coverage, opportunity presence and cost still need independent bounds and may dominate.

## Fresh generated U16 one-step VOI archive, no new runs

Exact original author-generated synthetic removal fixture metadata SHA efe13c851e14f6ef6c8e828c65d8884a05f77b601fe957dd62f0c9e6719e3ccb. FIT/CAL/GATE/shifted HELD each 32 distinct world seeds, 4 designed strata (reciprocal/decoy/guarded_shared/mixed) ×8 seeds; GATE at5000 links, shifted HELD10000; not a random iid pooled mixture. FIT/CAL excluded. Existing learned gate was rejected; no new model. Here three original static selectors (FIT-frozen terminal, guarantee, completion) reconstructed exactly from stored preaction feature ranks and all-in cost formula. All reconstructed gain totals and work match original summary for all 6 split/arm combinations. Raw outcome gains are scalar, **not independent per-case proof receipts**; report does not pretend to replay unsafe positivity. Best-case zero-unsafe upper is arithmetic hypothetical only. The opportunity event is positive actual hindsight best one-step gain among recorded alternatives, **not a deployable policy**; missed event equals selected gain<actual max. Compare all-in cost against fixed terminal, not the hindsight oracle. This differs from GY27's full exact closure opportunity.

Illustrative 120 tests =2 splits×4 families×3 arms×5 constraints; eta=1/2400. Even perfect zero-failure 8 eligible owners would have upper 0.622016; hypothetical 32 iid owners zero-failure upper0.215906 (not valid to apply as pooled bound here). Ideal zero-failure needs 152 accepted eligible groups for unsafe target .05, 74 verified-opportunity eligible groups for miss target .10. These are counts per tested distribution/stratum at this allocation, not query counts. Distinct shifted HELD strata, existing terminal example:
|Family|owners|positive gain groups|actual opportunity-bearing|missed|upper miss (illustrative CP)|
|---|---:|---:|---:|---:|---:|
|decoy|8|8|8|0|0.622016|
|guarded_shared|8|6|8|2|0.835005|
|mixed|8|2|5|3|0.993503|
|reciprocal|8|7|8|1|0.746694|

All 24 static split-family-arm rows retain actual total work, fixed terminal work, separate normalized cost upper, lower coverage and opportunity bounds. All explicitly nonadmitted; no independent prospective group design attestation for this new risk target and no unsafe row replay. Family-only bounds are illustrative because new threshold and target were not prospectively registered with the original experiment. No extrapolation across shifted regime.

## How to use for future reach=1 gain model (conditional only)

If the structural reach proof independently guarantees binary gain for every eligible action, and a bucket contains multiple correlated actions per owner, let group-all-success and group-any-success indicators bracket the equal-owner mean gain pointwise. One-sided exact CP lower on all-success and upper on any-success then bracket expected equal-owner mean, **conditional on bucket presence** in iid whole owner groups. Allocate simultaneous error across both bounds and all fixed buckets; one predesignated representative per owner/bucket independent of outcomes alternatively estimates only that representative's policy distribution. No cherry-pick among multiple post-action outcomes. This still does not imply per-row conditional truth probability. If evaluating paired selected vs fixed static and both selected gains binary, D_i in {-1,0,1}; E[D]=P(D=1)-P(D=-1), lower CP for beneficial group minus upper CP for harmed group provides a valid sufficient paired gain test, with separate paired all-in work bound; otherwise use proved structural range and owner means. Never infer binary reach guarantee from finite archived observations (actual max gain1 in old panel is descriptive). Compare within target distribution, freeze new gates; current 8/group families cannot support narrow CP claims.

## Files

* `group_event_risk_certificate.py`, dependency-free add-on importing previous panel/accounting module.
* `test_group_event_risk_certificate.py`: 5/5 passing unittest, independent exact tail oracle, one-eligible denominator and multiple correlated query controls, absent eligible/censored handling, distinct target pin, callback and no execution tests.
* `benchmark_group_event_gy27.py`, `GY27_GROUP_EVENT_RISK_DIAGNOSTIC.json`
* `benchmark_group_event_voi.py`, `U16_VOI_GROUP_EVENT_DIAGNOSTIC.json`

Recommendation: optional research calibration gate only after genuinely prospective owner sampling and positive same-objective operator headroom. Neither current panel supports narrow statistical risk or learned activation. No repository/native/model changes.
