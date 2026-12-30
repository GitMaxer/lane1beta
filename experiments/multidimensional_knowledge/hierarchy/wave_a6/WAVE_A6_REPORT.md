# A6 covariance-conditioned local prototype geometry — strong controlled rare/few-shot result

24 actual fresh runs seeds263/269/277 × additive/entangled × balanced/new-heavy × stationary/nonstationary; 1184 labels/512D. 4/4 deterministic tests, actual one thread72.815s peakRSS262360KiB. All32 designated rare new leaves exactly four actual train observations, unchanged in heavy arm. 960 seen leaf classes; separate unknown validation(32) and unknown test(32) classes, never trained, distinct heldout high-order and explicit rare compositions. Output taxonomy facet metadata is supplied; queries use sensory vectors only. Ordinal membership ranks computed over actually learned class inventory; no target or hidden active group at inference. Fixed conditional exclusivity justified only in this typed synthetic world.

## Genuine improvement, not merely calibration

Raw top1 across actual known facets before refusal / actual correct accepted (same validation open-set margin gate for ALL models), averaged24:

| Heldout | Dense | A5 mixed | Local prototype |
|---|---:|---:|---:|
| Old original | 1.000/.997 | .998/.962 | .999/.975 |
| Old shifted | .998/.954 | .985/.854 | .991/.910 |
| New | .958/.948 | .936/.837 | **.985/.930** |
| High-order | .869/.844 | .786/.626 | **.959/.871** |
| Explicit rare-composition panel | .764/.737 | .688/.547 | **.923/.802** |
| Known facets alongside unknown | .936/.911 | .893/.759 | **.977/.912** |

Actual four-shot rare leaf top1 .706 on high-order and .688 on explicit rare vs dense .001/.001, mixed0/0. After refusal correct accepted .319/.313 vs0 in both controls. Across all8 sensor/imbalance/phase conditions explicit rare top1 .551–.801, dense≤.005. Independent multi-label high-order leaf microF1 (common validation score quantile policy, not forced ranking) prototype .850 vs dense .814 and mixed .686. New sensor data shift and entanglement reduce rare performance but no condition reversal. Genuine prototype representation benefit in this synthetic regime.

Unknown test refusal prototype .951 vs dense .969/mixed .950 (known false refusal ~.086 vs .087/.236). This is a conservative confidence threshold calibrated on separate unknown classes, not perfect open-set posterior or arbitrary unknown-role answer. Prototype ranking improvement does not imply all correct outputs accepted; rare confidence calibration rejects many correct rare candidates. Old shifted and new correct-accepted can be lower than dense despite better raw rankings. No natural language, causal semantics, autonomous ontology, native or default claim.

## Multi-parent routing and local updates

Shared unsupervised old sensory PCA192 + residual append128, per-facet pooled within-class covariance and local conditional class means, sparse176 coefficient indices/weights per leaf, projected coarse head. Parent/grand routing from actual independently witnessed observed membership containment, all arms same graph. High-order routed coarse F1 prototype .826 vs its direct .591 (dense routed .804/direct .653); old routed .182 vs direct .635 because sparse witness coverage excludes many valid associations. No reliable universal hierarchy guarantee; use routing as uncertainty-qualified evidence, not replace coarse predictions.

Old sensor axes/UID/coordinate prefix byte-exact24/24. Original observed class counts/sums immutable; new event adds sparse contribution to exactly8 leaf rows and global moment; untouched counts/sums exact24/24, independently reconstructed one-event addition sum/cov error0. Pooled recomputation may change all final class evidence, not fully local behavioral protection. Old prototype anchors are stable observed source statistics, not fixed scores.

Independent postflight fixed row replacement (actual new source row7 replaced by existing actual row13; no new model fit, no heldout) all24 exact counts and untouched row bytes, touched union15–16 leaves. Whole raw sum max3.553e-14, total max2.274e-12, covariance moment max1.137e-12 vs independent full corrected replay different block size. Mean arithmetic update1.19ms vs replay100.15ms; postflight wall15.700s peakRSS391852KiB. Numerical equality within tolerance, not semantic unlearning or live transaction; source replacement assumes independently authorized observed evidence.

## Numeric memory and direct cost

Prototype inference arrays3,904,256B ≤ A4 cap4,045,648 vs dense4,859,136/mixed4,024,608; numeric payload only, not whole runtime. Resident old+new local moment/sum arrays12,607,488B plus affine stats6,964,488B, explicitly larger training state. No hidden persistent dense leaf matrix: direct prediction reconstructs one bounded per-facet sparse coefficient block then BLAS. Measured 512-row high-order median3 batch mean prototype9.277ms vs dense6.914/mixed9.853; fit257.7ms vs dense18.8/mixed426.5 (common affine stats excluded, prototype includes local stats and basis). No broad speed win.

## Decision and next gate

First substantial scale rare/few-shot positive under structured exclusive facets and additive/partially entangled sensors. Do not equate to open-world natural category discovery: A6 class-conditional covariance assumes one leaf per facet, parent cooccurrences simple. Next A7 independent nonlinear sensor family with variable within-facet label cardinality (0/1/2), contradictory/common-mode evidence, conditional parent memberships and unknown cooccurring known labels, no forced top1. Test generalized conditional covariance/prototypes and strongest dense controls prospectively; if favorable structure violated, report failure.
