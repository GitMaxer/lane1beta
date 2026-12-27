# Night Lab round 06 — native shared-afferent observability and role/filler continuity

Baseline: `cb16ef339b45f43fb7a0eda2b58cb0411b7a8ccd`. **Observation-only**, disposable CPU tiny fixtures. No production source, trainer, topology, chemistry, checkpoint, main, G3 or GPU change. Rank **E4/I5/C1/R0 = 17** (evidence from actual reduced native paths, substantial diagnostic/experimental value, low implementation cost, no living change). No evidence of useful natural-language generation or slot release.

Reproduction:
```bash
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round06_observability.py --output /tmp/round06.json
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_round06_observability.py tests/test_nightlab_round05_response.py tests/test_trace_role_geometry.py tests/test_trace_capture.py
```

[Probe source](../../../tools/probes/nightlab_round06_observability.py) and [full JSON evidence](round-06-observability-evidence.json); SHA256 `d8fcea14ed26ceb191a3bcf22d8e56591d527273f8ac8207f4acedcbb1db167e`. **216 actual physical ticks / 18 arms**: 192 eventful study ticks including exact repeated baseline, 24 silent-control ticks. All exact owner rollbacks verified.

## 1. Conditional, not global observability

The actual `grounded_zone_trace` assigns each physical destination's positive Mesh mass to its final source zone, excludes recurrence/silence from fresh mass, multiplies by that zone's observed physical FF vector, then adaptive-average-pools four temporal bins. Let `m[t,z]` be fresh actual mass, `x[t,z]` the captured common-input zone afferent, and `alpha[t] = sum_{k : t in I[k]} 1/len(I[k])` for adaptive pooling windows `I[k] = [floor(k*T/B), ceil((k+1)*T/B))`. The pooled pre-normalization vector is

```
v = A m, where A[:, t,z] = alpha[t] * x[t,z].
u = v / ||v||   (if nonzero; numerical floor guards separate).
J = (I - uu^T) A / ||v||.
```

This is an exact algebraic conditional Jacobian with time, FF, support, history, and other physical channels **fixed**, not a gradient of the living recurrent organism. If exposed zones receive the same `x[t]`, every same-tick transfer `d=e[t,z]-e[t,z']` is in `ker A ⊆ ker J` regardless of mass amplitude, and scaling all fresh mass is in the additional normalization/radial kernel. For fixed prior/history the native first384 non-role features are functions of `u` and prior only. Different time directions may survive; changes to actual Mesh population/rates or dynamic spike feedback may also survive, so this is not a claim that the entire living network is rank1 or unable to learn semantic roles.

## 2. Real physical receipt, onset vs continuation

Use Round05 tiny native Flat fixture: Cortex3×128, real Integrated.present, real CoincidenceLanguageLoop.predict, 32-column initial (not trained) projector, controlled active route [0,1] and one dormant zone, no stochastic neuron noise in disposable fixture. Six ticks per logical window, two positions. Same exact in-memory original owner state is restored before and after each arm; no checkpoint recreation. Two separately initialized wiring anchors (seed19/c_m=2 and seed73/c_m=1) are not cross-seed transfer evidence. Every actual captured exposed FF vector is **bitwise common**, and native destination support is checked. An independent Python loop over actual destination/source/mass receipts and explicit adaptive-pooling weights reconstructs native pooled vector (does not reuse native pooling code). FP64 independent normalized afferent/history/binding reproduction agrees with the actual FP32 SLL. Exact raw decoder score comparison with native read @ actual W.

Per unannotated baseline:
| Fixed tiny anchor, position | Raw rank exposed12 | Normalized rank exposed12 | Normalized rank fresh-positive only | Zone-transfer rank | Temporal contrast rank |
|---|---:|---:|---:|---:|---:|
| 19 onset | 2 | 1 | 0 | 0 | 1 |
| 19 continuation | 4 | 3 | 1 | 0 | 2 |
| 73 onset | 1 | 0 | 0 | 0 | 0 |
| 73 continuation | 4 | 2 | 1 | 0 | 2 |

Threshold in every receipt: max(1e-6 absolute, 1e-7*largest singular value), disclosed and not a universal mathematical rank. Fresh-positive columns are the two-sided locally feasible mass axes under nonnegativity; observed-but-zero mass columns should not be mistaken for feasible arbitrary signed intervention. Relative rank depends on actual directions and chosen physical horizon.

All tested same-tick exposed-zone contrasts have **A C = 0 and J C = 0 exactly**. Independent conditional positive/negative 25%-of-minimum-mass exchange in actual two-source fresh ticks leaves normalized vector unchanged to ≤3.2e-17 in the original baseline pair receipts. This tests the mass kernel algebra, not physical weight capacity to realize arbitrarily chosen mass. Maximum independent raw pooled-vector error across all reported arms ≤1.52e-6 L2. Deliberately changing the common input (same route, all zones still common) creates genuine new physical receipts and nonzero score displacement at onset and next position. Therefore the null is specifically conditional on the common input, not a bad frozen/silent fixture.

## 3. Native role gate distinguishes role swap, but can lose the identity at continuation

An actual small native CompositionalVSABPEEncoder with 8×256 binary sparse SDR, 5 active bins per block and exact operator manifest supplies fixture base token IDs 3/4/5/6 (AGENT/ACTION/RECIPIENT/OBJECT). Checkout has no full GPT2 assets; this tests the real base-code and role operators on controlled IDs, **not BPE language or a parser**. The production role-VSA cleanup selects the correct filler in both role-swapped scenes. External input-side role annotation is supplied to the actual existing `_active_role_aligned_trace` gate around the native prediction, after the same physical drive; this is a deliberate isolated gate control and does not claim that a real text prompt natively produces this annotation. Identical controlled drives isolate the gate from wholesale prompt changes. All arms retain real physiology, eventful Mesh, and the same exact owner state/weights.

Additional read-only role operator sweep covers every assignment of eight disjoint four-base-token groups (24 permutations × 4 query roles × 8 groups) per independent tiny encoder seed. 768/768 exact cleanup each seed, 1536/1536 total, minimum signed role-candidate bipolar-correlation margin 52 (seed19) and 60 (seed73), no margin ≤0. This verifies small distinct-filler retrieval only; not proof of generalized relation comprehension, role-span accuracy, real text retrieval or a whole 50,257-token vocabulary.

| Comparison, same physical first-token receipt | Seed19 | Seed73 |
|---|---:|---:|
| AGENT↔OBJECT swap: native onset binding L2 | 1.283083 | 1.401675 |
| Swap: actual raw onset logit L2 | .309505 | .318517 |
| Same prescribed next physical input, trace removed: feature and logit L2 | **0 exact** | **0 exact** |
| Same next input, annotation intentionally retained: continuation binding L2 | 1.257922 | 1.404876 |
| Same retained annotation: actual raw continuation logit L2 | .318737 | .326364 |

Identity-specific role information entered the existing binding block (coordinates128:384); when annotation was removed, the next position used prior `last_features[64:128]`, which is independent of which role filler occupied the preceding binding. Same forced continuation then exactly erased the role difference. This is stronger than a generic low-rank claim because it is a reproducible **identity-not-retained** counterexample in the real current SLL. Presence of an annotation can nevertheless leave a history effect: unannotated vs annotated onset leads to continuation-feature L2 .604939/.660366 and logit L2 .151863/.185572 even after trace removal. The common .25 scaling of the preceding history can be retained while the original identity distinction disappears. Under actual free generation, different chosen tokens can produce different physical suffixes; this experiment deliberately fixes the next physical input rather than asserting free paths always coalesce.

The persistent annotation arm is an upper control for a genuinely observed signal, **not** a proposed default: maintaining externally supplied role traces into free generation must be justified by user-approved semantics/provenance, no answer leakage, and exact living-state/retention evaluation. There is also a native silent control, with high capacitance and no FF strength, in which both annotations and ordinary input yield no physical event and zero features/logits. External role trace alone cannot authorize an event.

## 4. A second exact kernel in the role gate

The current role branch computes `r[b] = Σ_k R[k,b]` and `g = N(D(s) r)`, where `s[b] = mean_t abs(mesh_bins[t,b])` is **actual post-Mesh support**, `D(s)` diagonal and `N` same nonzero normalization. The rank of block-summation alone is 256 and its linear kernel dimension **1792** in ambient 2048-D coordinates. If nonzero branch, `m = count(s > 0)`, conditional Jacobian of normalized role binding has rank `m−1` (before thresholding/numerical-floor reporting) and full ambient nullity `2048−(m−1)`. This is an ambient continuous diagnostic, not a claim that 1792 discrete independent learned role codes exist.

In both actual eventful onset arms all 256 support bins are nonzero and measured conditional rank 255; actual sparse trace has 36 / 34 nonzero aggregate bins. A role-code block cyclic permutation (an admissible 8×256 sparse-as-shape **counterfactual gate tensor**, not asserted to be any native token) changes the original SDR L2 by 8.831761/8.944272 while retaining identical per-bin sum. It yields **bitwise identical** actual native readout features and logits (both positions) despite actual physical Mesh exposure. This isolates an existing quotient map after VSA cleanup; changing binding operators upstream cannot recover a lost distinction if two role-sum signatures already collide. No claim of a collision among genuine language tokens; the actual small token pair above has distinct sums. For proposed corpora, audit exact role-sum collisions and near collisions separately from role operator retrieval errors and physical exposure.

## 5. Minimal intervention feasibility and priorities for external trainer

For paired desired distinct outputs A/B under unit-norm projector columns `w_A,w_B` (or column norms bounded by 1), with actual native read vectors `r_A,r_B`, opposing content margins are `m_A = r_A·(w_A−w_B)`, `m_B = −r_B·(w_A−w_B)`. Then
```
m_A + m_B = (r_A-r_B) · (w_A-w_B) <= 2 ||r_A-r_B||
min(m_A,m_B) <= ||r_A-r_B||.
```
Every comparison stores this independently measured upper bound, applicable only when the desired native tokens actually differ and column norms obey the bound. Identical vectors make positive opposing margins impossible for any shared linear decoder, irrespective of Dual/ExactTangent optimization; no optimization of decoder weights alone can fix a genuine collision. This is for pairwise foil margins only, never a proof of all-vocabulary feasibility or quality.

Recommended next experiment (when exact G3 authorized): measure native same-anchor onset/forced-equal-prefix/free-prefix path pairs by verified prompt role spans and family holdout; keep annotation-presence, passive presence, and query role separate. Compute actual pairwise read-vector margin upper bounds; split silent/unsupported / exact sum collision / weak direction / adequate separation. If annotation identity is absent in unannotated continuation, determine whether recurrent physical state or emitted prefix can reproduce it; do not simply replay gold role cues as a hidden response route. Continue measuring raw signed mass transfer and true native finite response with row-mass support preservation (Round05); do not introduce zone-specific FF to bypass common-input physiology. Positive role cleanup and a separable onset do not establish persistent semantic knowledge, safe transfer, or useful natural generation.

## Verification

Final independent selected regression gate: **56 passed** (32.73 s), including two full native same-owner anchors, actual silent-Mesh negative control, complete tiny-base role permutation sweep, previous Round05 physical response, existing role geometry and capture tests. Exact baseline source is unchanged. The artifact only adds probe, regression tests and research evidence.
