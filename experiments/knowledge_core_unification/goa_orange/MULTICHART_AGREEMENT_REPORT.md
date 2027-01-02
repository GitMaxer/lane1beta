# CSA28 — calibrated two-source numerical discrepancy and missing-view boundary

**Decision: discrepancy is a useful selective candidate diagnostic, not factual reliability, identity authentication or a mandatory veto of joint geometry.** Fresh MHEALTH splits show meaningful error/coverage tradeoff. Strong same-budget model controls sometimes outperform equal fusion on the same accepted cohort. Independent typed HKB component gate is expensive and still weak in a small controlled dataset. No default, graph search, native operation or HKB write in serving.

## Mechanism and exact cost

Two independently FIT-fitted source maps use the same measured target rank2 basis and target normalization from the same observed target anchor rows; correlated source views are not independent evidence votes. Compact `AgreementOperator` stores original two source coefficient blocks and two intercepts (rather than baked equal-fusion intercept), exact single-source predictions `p_A,p_B`, equal fusion `(p_A+p_B)/2`. Extra one rank-vector =16 bytes: **800B** vs joint/equal/FIT fusion784B, single528B; score threshold additional scalar8B, total808B logical numeric serving budget, source roles/metadata/receipts separate. All same rank2 and explicit unknown six target dimensions; controls fit under same 808B cap. Equal-fusion parity to2e−14, exact individual single prediction bytes. No missing coordinates filled.

Discrepancy score = mean squared latent difference `||p_A-p_B||²/r`. Same retained model budget confidence controls: maximum normalized source-coordinate norm across views, maximum predicted overlap norm, reproducible identity-hash random. Source norm uses already retained normalization, no hidden FIT neighbor archive; no claim to beat every possible larger-memory confidence estimator. Two fixed CAL score quantiles .5/.8 use exact rational actor weights to avoid floating rank-boundary drift; ties included, actual coverage explicit. Gate active only when every independent CAL actor represented among accepted rows and CAL conditional projected MSE improves ≥5% vs unfiltered equal fusion. Both individual source maps and equal fusion additionally must independently CAL-qualify (CSA27 numeric gain ≥5%, measured energy coverage ≥.30). One gate per fixed quantile, no selecting threshold/score from HELD. This is finite conditional-risk calibration, not a conformal/distribution-free accuracy guarantee (only three CAL actors). Repeated source windows do not increase independent votes. Refusal conveys only numerical discrepancy, not incorrect identity or contradictory facts.

Numeric source interface requires exact matching supplied identity strings before any scoring; actual HKB typed boundary separately verifies real current packet/anchor associations and exact support. With one view physically unavailable, an already independently CAL-qualified single map can provide explicitly single-source candidate, without inventing missing view; both missing/unqualified refuses. With both observed but mismatched identity or discrepancy refusal, no single substitution. If individual maps are unqualified, discrepancy gate unavailable rather than vetoing independently qualified joint model (important CSA27 complementary fixture).

## Real synchronized MHEALTH

Same pinned [MHEALTH UCI archive DOI 10.24432/C5TW22](https://doi.org/10.24432/C5TW22) and measured accelerometer-only 480 exact row-window descriptors as CSA27, excluding ECG/gyro/mag from parsing/use. **New split seeds 13001/13003/13007/13009/13033/13037**, 18 split×target-device cases, five FIT /three CAL /two HELD distinct actors within each split, eight known/four whole held activities. Repeated splits/three target roles are not iid. Target absent from source NPZ; fixed 20 A-opt or D-opt source-only target anchors, contiguous full160 control. Source+query acquisition of both charts charged; 20 target rows1,280B versus full10,240B, common CAL144 rows9,216B. Actual source/query rows and memory accounted. Source selection commitment before FIT target reads, exact predictions and scores committed before CAL target opens, all CAL gate/status/missing/mismatch decisions committed before HELD target audit. No target/HELD labels in selection or gate scores. 1,512 model/gate/scope rows and108 missing/identity stress summaries across54 acquisition cases.

### Unconditional and selective controls

Held-new projected MSE, mean over panels, exact same rank/basis within acquisition. Fixed source score matched-coverage audit ranks only observed source scores within each evaluation scope to keep exact50% row counts; does not determine deployed threshold, and no HELD outcomes choose rankings. Actor-weighted error on served rows. Same map budget controls; diagnostic full RMS available in compressed results but not a retrieved fact.

|Acquisition|Equal fusion all|Discrepancy matched50%|Source norm matched50%|Prediction norm matched50%|Random matched50%|
|---|---:|---:|---:|---:|---:|
|A-opt20|1.372|1.220|1.586|1.455|1.627|
|D-opt20|1.585|1.514|1.532|1.670|1.796|
|Full160|1.448|1.027|1.787|1.360|1.661|

At matched50% discrepancy outperforms all three compact score controls in aggregate across these acquisition arms, but low absolute error still not guaranteed. Actual CAL threshold (nominal50%) results, **same actually-served panels' all-query baseline** compared to conditional served error, not different cohorts:

|Acquisition|CAL-active panels|Held-new served|Paired unfiltered→served MSE|Paired improvement panels|
|---|---:|---:|---:|---:|
|A-opt20|15/18|189/576 (32.8%)|1.262 → .870|14/15|
|D-opt20|16/18|177/576 (30.7%)|1.448 → .875|13/16|
|Full160|18/18|201/576 (34.9%)|1.448 → .875|16/18|

Nominal80% often serves more but fewer gates activate (12/18,11/18,15/18 respectively), held-new served254/576,228/576,308/576, so no universal source context reliability. Baseline known fusion/joint MSE A-opt20 .569/.524, D-opt20 .679/.553, full .418/.370. Actual discrepancy50% known paired error .512→.403 (551/1152), .722→.548 (631/1152), .418→.306 (640/1152). Conditional error reductions come with major coverage loss; all-score controls actual CAL activation, served counts and risk preserved. Do not equate selected subset mean to universal accuracy.

**Strong same-subset target model control:** on exactly the discrepancy-ranked matched50% held-new queries, equal fusion/joint/FIT-best single/FIT-learned fusion MSE A-opt20 `1.220/1.236/1.138/1.113`, D-opt20 `1.514/1.345/1.429/1.448`, full `1.027/1.030/1.036/1.031`. Thus discrepancy is useful *as a score*, not proof that equal fusion is optimal on easy queries; learned fusion/single/joint can win on exact same cohort. No model selection based on these audited results. Keep unconditional joint/single/late fusion incumbents; independent local calibration needed for any future selection.

### Missing and mismatched-view stress

Deterministic source-ID hash removes one actual source view in 2,628 of5,184 repeated held query/acquisition evaluations. All2,628 have independently CAL-qualified remaining single map in this dataset and return the independently qualified single overlap (2e−14 scalar/batch parity), no missing view fill. Other synthetic unqualified/missing-both cases explicitly refuse. Typed HKB missing source boundary below more conservative; no automatic numeric substitution there.

10,368/10,368 deliberately mismatched actual query-window identities (adjacent window or cross-actor window) refused by exact ID check before numeric geometry. This is caller-supplied exact identity matching, not identity authentication by HDC. Diagnostic discrepancy threshold alone flags only2,885/5,184 adjacent wrong pairs and2,679/5,184 cross-actor wrong pairs, versus2,536/5,184 genuine pairs; poor discriminator, many genuine views legitimately differ. Never use discrepancy to claim identity fraud or independent source contradiction. Exact typed current source remains authoritative input. Targets never consulted during mismatch decisions.

## Actual HKB boundary and authored context revision

`compare_hkb_agreement_current` requires three separately independently CAL-qualified `MultiMapProof` objects for source A, source B and equal fusion, same exact current source-support/target-support snapshots, actor partitions, rank, tolerance and CAL energy policy. Strict existing source-current refit rejects forged/stale/foreign or expanded proof before output. Three proof paths each re-read current supports + queries and exact-refit; intentionally not cached/shared. CAL threshold then recomputed from exactly requalified independent CAL anchors only. Query source A/B exact typed packet/anchor/identity required. Missing/mismatched query source refuses, **no HKB numeric fallback** without a separately qualified typed single-query route. Returned agreement candidate only with explicit rank/unknown complement, exact typed source roles/pins; disagreement not evidence contradiction. Triple read/refit actually costs360 HKB query calls per 12-query batch with 20 FIT +12 CAL (three groups×four rows) and two source charts, median refit~89ms; direct held12 target calls cheaper if facts available. No latency win or serving recommendation.

3 seeds × widths4/8 × complementary/redundant authored source fixtures =12 owners. Complementary all6 joint independently CAL-qualified but single/fusion proofs absent, gate correctly refuses with zero additional reads; joint remains separate candidate. Redundant all6 have required proofs; fixed nominal50% gate activates5/6 (all three CAL groups present plus independent gain), serves30/72 held query candidates; active panels paired unfiltered MSE .000812→.000707 mean but only2/5 panels improve (small weak benefit). Under previous one-row-per-CAL-group fixture, all6 gates correctly refused because selecting half cannot preserve all six groups; the 3 groups×4 repeated observations design makes group-complete selective calibration feasible without increasing independent group count. No HKB threshold tuning from held data.

Explicit same-identity query source-B revision (+.06 first coordinate, new current observation, both witness revisions) increases discrepancy in all6 redundant owners, three previously accepted now refused, two already refused and one gate inactive. 66/66 unrelated query statuses/overlaps/discrepancies exact, independent CAL gate unchanged. This is a typed numerical change, not identity mismatch or factual contradiction. Actual model/support proof remains exact current, query source revisions measured fresh. Missing source B or exchanged query packet refuses typed path before agreement, no target query acquisition. Controlled source mutations are fixtures; read-only serving itself unchanged. No native organism result.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_multichart_agreement --archive /path/to/mhealth.zip --shards /path/to/goa-multichart-agreement
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_hkb_multichart_agreement
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_multichart_agreement
```

Compressed outputs preserve CAL scores/gates, risk/coverage, distinct model/score controls, source exact target-symbol commitments, simulated missing/mismatch diagnostics, actual typed current costs and query revision locality. Agreement score promising only as optional bounded numerical confidence diagnostic for appropriately qualified source maps. No factual reliability or identity claim and no graph/native integration.
