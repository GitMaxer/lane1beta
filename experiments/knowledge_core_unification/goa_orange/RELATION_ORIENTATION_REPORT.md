# CSA36 — explicit same-source context relation orientation

Research numerical candidates only; no HKB write/source authority, graph traversal, native runtime or inferred causal law.

## Mechanism

A directed relation is formed only from two explicitly supplied, distinct source endpoints in the same actor and same observed device view, with actor/context/view/coordinate source SHA. Swapping endpoints negates the numerical displacement exactly. These are relations between observed context-state aggregates, **not** chronological transitions, causal interventions or independent evidence about target facts.

For standardized source endpoints x1,x2, displacement D=x2−x1 and midpoint M=(x1+x2)/2, learn directed target displacement y2−y1. Context-gated atlas uses FIT actor-weighted source midpoint kmeans (four centers, temperature from FIT source distances) and soft gate coefficients g_k(M). Fit shared regularized linear model on concatenated g_k(M)*D; gate midpoint invariant under reversal, so zero displacement and swap are exact. Strong equal-size controls: random source centers with same gate representation, and linear midpoint context (FIT PCA three axes; features D and three context-coordinate×D products). Global displacement ridge and direct endpoint affine-difference ridge smaller; standardized identity and zero baselines. Direct typed context pair mean and context-residual ridge use explicitly observed source activity pair labels and measured target FIT displacement, not inferred target labels. For unobserved/unselected context pairs all direct controls use **exact strongest FIT-selected global displacement fallback**, never the residual map trained on centered within-known contexts; numerical fallback is not permission.

Strong actual-budget direct control: compute global-vs-direct-pair mean gains under actor-held FIT CV, prioritize positive gains only, store target displacement vector and exact observed pair key up to the gated model parameter budget, retain one globally selected fallback. No source origin filler or graph expansion. FIT normalization per fold, same four ridge fractions / four actor-held FIT folds; all target measures use FIT-target standardization. Source/target endpoint tables separately pinned; actual CAL/HELD target files opened only after all numerical source predictions and diagnostic score hashes committed. No HELD optimization.

## Real datasets / split

WISDM UCI 10.24432/C5HK59 outer SHA 6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469, inner SHA 1cf32e8d3a0ecc101bd299fba22545273dcb7de1c9565e0b7844abdfbc6b1695, exact prior descriptor cache SHA (without trailing newline) e576fbf211d496a4b448a5f45d11b8cc8771fef955be8e410196415c5b48c316. 51 participants, 899 available paired actor/activity observations (two actual nonoverlapping 10s descriptor windows averaged per device/activity). Phone/watch matched by coarse actual actor/context ID; not synchronous or independent source witnesses. Six fresh seeds both directions, 24 FIT/12 CAL/15 HELD actors disjoint. Both FIT and CAL limited to the same 12 known source contexts; HELD includes six entirely omitted contexts. All within-actor distinct explicit endpoint pairs, actor-weighted not pair-weighted: 1,508–1,540 FIT relations per panel, 26,410 held source relation instances over 12 panels; repeated pairs/seeds not independent observations. Source participant ID only grouping/provenance, never prediction features.

Independent replication MHEALTH UCI 10.24432/C5TW22 archive SHA 16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0; see MULTICHART_ACQUISITION_REPORT for authors/extraction. 480 actual synchronized disjoint 2s accelerometer windows, same raw time rows, four per actor/activity, averaged to120 endpoint aggregates; only acceleration channels (no ECG/gyro/mag). Six fresh rotated directed-device panels (all three sensor role pairs both ways), 5 FIT/3 CAL/2 HELD actors, eight known FIT/CAL activities, four omitted. 792 held relations. CAL minimum eight independent actors retained unchanged: all qualification explicitly refuses due to inadequate CAL groups. This is a separate measurement-domain control, not a way to tune the WISDM policy.

## Results: raw relation prediction

WISDM 12 panels ×9 baseline arms ×3 scopes =324 summaries /237,690 held predictions, budget direct adds26,410 (same underlying relation instances). MHEALTH 6 panels ×9×3=162 summaries/7,128 predictions, budget direct adds792. **All exact source pair reversals have zero numerical deviation** (including direct budget fallback). No evidence that this mathematical property establishes target accuracy.

Mean panel target standardized displacement RMS, lower better (angle success ≤45° separately in artifacts):

| Source→target | relation context | global | gated | equal linear context | equal random gate | direct pair mean | budget direct pair |
|---|---|---:|---:|---:|---:|---:|---:|
| phone→watch | known/known | 1.073 | 1.016 | 1.054 | 1.042 | .762 | .852 |
| phone→watch | known/new | 1.089 | 1.065 | 1.109 | 1.093 | 1.089 | 1.089 |
| phone→watch | new/new | 1.121 | 1.127 | 1.175 | 1.158 | 1.121 | 1.121 |
| watch→phone | known/known | .951 | .926 | .910 | .936 | .821 | .846 |
| watch→phone | known/new | 1.008 | 1.009 | 1.006 | 1.003 | 1.008 | 1.008 |
| watch→phone | new/new | 1.053 | 1.084 | 1.072 | 1.058 | 1.053 | 1.053 |
| MHEALTH | known/known | .664 | .574 | .553 | .577 | .358 | .387 |
| MHEALTH | known/new | .945 | .934 | .931 | .903 | .945 | .945 |
| MHEALTH | new/new | 1.076 | 1.204 | 1.021 | 1.025 | 1.076 | 1.076 |

Gated improves global on all12 WISDM known panels,11/12 over random gate,6/12 equal linear context; mixed known/new beats global9/12, both-new6/12 (weaker mean RMS). But direct pair means dominate known contexts even at **actual equal memory budget**: budget direct wins vs gated12/12 WISDM (mean RMS .849 vs .971, ≤45° .609 vs .519) and6/6 MHEALTH (.387 vs .574, ≤45° .929 vs .869). Full direct residual known RMS .751/.806 WISDM phone/watch (~.779 combined), MHEALTH .360, no benefit universal geometric gating. Unknown pair fallback all direct arms identical to selected global, no relation origin inferred. Under wholly novel contexts neither gated nor direct prediction is verified; independent CAL does not cover these contexts.

## Context-local selective diagnostic

Operational target is **directional quality**, not magnitude or factual correctness. Predicted and target displacement with norm≤.05 undefined (counted failures); angle success ≤45°. CAL known contexts only: choose broadest empirical ≥80% angle success with ≥8 served actors, examine local/global orientation agreement, source midpoint novelty, gate certainty/entropy, predicted norm, source displacement norm, deterministic random. Retrospective matched50% held mass is diagnostic only. Numerical extrapolation of thresholds to omitted pairs provides failure evidence, never runtime permission: every omitted context explicitly refuses operationally. Gated agreement CAL qualifies12/12, HELD known coverage .400, angle success .769; predicted norm .524/.771. Omitted-new numerical extrapolation .275/.573 and .393/.596 respectively. Simple magnitude generally beats agreement at matched50% (.783 vs .722 known). Context novelty/entropy poor. No general confidence gate recommended.

Useful strict alternative: independent CAL per **exact observed unordered context pair**, ≥8 distinct actors and empirical ≥80% direction success. Permit candidate only that same pair; no unknown context qualification. On WISDM known/known:

| Model | qualified coverage | HELD angle success | simple predicted norm at matched held coverage |
|---|---:|---:|---:|
| gated | .361 | .878 | .843 |
| global | .328 | .864 | .825 |
| full direct mean | .512 | .894 | .892 |
| full direct residual | .507 | .893 | .894 |
| budget direct mean | .464 | .888 | .875 |

All12 panels have at least one independently CAL-qualified known pair. Typed gate improves directional selectivity over same-coverage magnitude for global/gated, but direct mean already strongest at high known coverage. Matched coverage comparator is retrospective, not a deployable policy. Empirical gate does not guarantee future risk, and orientation-selected subset may have larger absolute RMS due to displacement magnitude. MHEALTH gate refuses all because only3 CAL actors. No novel context served in any operational policy. Practical candidate is explicit pair reliability + strong budget direct predictor and unknown-context refusal, not uncontrolled local context geometry.

## Cost

WISDM global/endpoint1152B, gated/random5000B, linear context5016B, full pair mean14,220B and residual15,372B, budget direct4,926B (37 FIT CV-selected pairs) at 5000B cap, plus common 384B FIT source/target normalization. Median fit CPU gated9.1ms/random2.8ms/linear1.5ms/global.28ms/pair mean18.2ms; batched CAL+HELD candidate read1.86/1.69/.70/.15/4.08ms respectively (no native/HKB latency). Budget direct only stores target displacement vectors and exact source pair keys, no source origin reconstruction, unselected contexts use global. MHEALTH budget2139–2280B (23–25 pairs) vs gated2312B. All source/target endpoint bytes charged, pair multiplicity not additional source read votes.

## Reproduction

    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_relation_orientation --cache /path/atlas-descriptors.json --shards /path/csa36 > csa36.json
    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_relation_orientation_mhealth --archive /path/mhealth.zip --shards /path/csa36m > csa36m.json
    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_budget_relation_pair --shards /path/csa36 > csa36budget.json
    OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_budget_relation_pair --shards /path/csa36m > csa36mbudget.json

Complete compressed result summaries and exact source/target split manifests included. No raw sensor data committed.
203/203 complete atlas tests passed locally.
