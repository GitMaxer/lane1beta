# CAM Phase X — signed directional coherence and ordered native preparation

**Status: synthetic native scientific diagnostic; no G3 admission, production activation, external decoder installation or main update.** Phases VIII–IX showed training fit/partial responses without transferred contextual STOP/GO competence. The crucial question is whether native differences point in a transferable signed direction, not merely whether their L2 distances are nonzero.

## A. Two complementary mathematical diagnostics

For each declared matched-prefix STOP/GO pair, independently prepare each prompt from the same exact settled trained receiver. Advance the shared reference prefix through the real physical native distribution path without motor commit. For each stage collect the actual signed difference `d_i = x_stop,i - x_go,i`:

- raw lexical sensory observation, native retrieved CA3 pole;
- actual preparation input, actual chosen answer query;
- actual pre-transmission Mesh source mix and actual post-temporal-codec token input, actual native pre-projection decoder coordinates `decoder_input(last_features)`, actual full registered-vocabulary logits.

All decoder/logit rows are admitted only with real final Mesh event. Verify exact native raw logits by the actual source dot product. Report zero direction and unobserved eventless separately. Earlier prompt/Mesh stages can be observed even if decoder event is absent.

For nonzero differences `u_i=d_i/||d_i||`. For each training family f, compute `mu_f = mean(u_i, i in f)`, then equal-family average `mu = (1/F) sum_f mu_f` and resultant `R=||mu||`. Directions from canceling forms are not normalized per-family into false certainty. The train-only axis `v=mu/R` exists only for a nondegenerate resultant. Report signed cosine `u_i·v`, raw projection `d_i·v` and unconditional positive count, with explicit scored denominator. For each training pair exclude **all forms of that family** when fitting the axis; fresh families are projected onto the full training axis and never contribute to fit. Family-level signed cosine matrix and exact bounded sign-flip enumeration are separate descriptive controls; do not treat repeated forms as independent or label the tail count a statistical p-value.

For a second, complementary factorization, stack family means into M and compute its SVD `M=U diag(s) V^T`. Leading energy `s1²/sum(s²)` can be large even when directions point in opposite signs. Orient the unique principal axis by its projection on the training mean. If top singular values tie numerically or the mean cannot identify sign, abstain; apply the same family exclusion and independent fresh projection. This explicitly distinguishes low-rank unsigned structure from a sign-consistent transfer direction.

To connect learned direction to native decision: true column difference `w = w_EOS-w_cont`, `d_i·w = stop_pair_margin+go_pair_margin`; opposite desired pairwise margins >=m require this sum >=2m. Report actual `cos(d_i,w)` when defined and both actual **full registered-vocab** target margins. Even a coherent diagnostic feature direction is not evidence that the actual native readout or local credit has learned to use it. Neither mean axis nor SVD axis is installed or used for native generation, and no reserve-guided model selection occurs.

## B. Ordered native preparation and physical controls

The repo already implements prompt-only order binding: recursive signed-permutation aggregation of the lexical vector sequence, temporally transmit once, then `q=normalize(normalize(native_CA3)+normalize(ordered_transmitted))`. The built-in `consistent` mode sends q into actual existing physical prep ticks and the downstream native answer path. The built-in `angle_control` rotates the tangent direction of the **prep input** relative to the native pole at equal angle but retains the same chosen q for the answer path on the same initial state. This is not a rotation of the actual decoder query, unlike Phase VII's earlier sensory residual control. Compare these two plus ordinary native prep, no altered logits or hard target routing. In Phase X no new learned sensory mapping is deployed.

Extend the established disposable training-only manifest/owner observer for exactly these explicit ordered modes with native/no-op tangent policy only. The observer records the actual preparation call input, chosen answer query, preparation clock and actual decoder query. Non-native ordered mode must not stack the separate tangent treatment. Both training and read-only capture verify actual query/receipt, and no-scope defaults remain unchanged. The native generation evaluator accepts non-default query mode only with detailed physical evidence, checks returned query mode, and preserves the prior default call/receipt contract.

Common Phase VI old-training anchor (four earlier trained families, two repetitions, same physical pilot); restore after every arm. Phase IX six counterbalanced new training families with two forms each, same 68 target positions per wave. Use a native CE pilot with recovery cap one, restore, then rebind its identical window schedule to each explicitly different query-mode manifest; all arms use identical supervised local contrastive credit (gain .5, margin .15, temperature .5). Require matching total ticks, every chronological actual token-frame ID, and the same observed preparation intervals and start ticks. All three native-trained, consistent-trained and prep-angle-trained arms are fixed before results.

Inference matrix (fixed): native-trained evaluated native, consistent and prep-angle; consistent-trained evaluated native and consistent; angle-trained evaluated prep-angle. Capture directional/conditional rows on all 12 new training pair forms and four new fresh families (unused marker combinations, new prefix/tail pairs, existing lexical vocabulary, no new tokens). Real independent free rollouts on six first-form training pairs, four fresh pairs and four old trained pairs; these are not old unseen retention acceptance or a new estimate of baseline preservation. No fresh data in either training wave. No claims of broad linguistic competence from this small shared lexical fixture.

Reproduce:

```sh
python -m tools.probes.cam_native_phase10 --seeds 17 31 53 --out phase10.json
python -m pytest -q tests/test_cam_direction_coherence.py
```

The CI fixture exercises both ordered train arms on one seed; the full study uses all three arms and three seeds. Original signed difference arrays are saved in the raw synthetic receipt to support independent arithmetic checking.

## Default no-scope parity against Phase IX

[Raw and projected receipts](cam_phase10_default_parity_2026-12-27.json).
Three default inference seeds: 27/33 raw digests match, all 33/33 under the
established explicit projection excluding generation wall latency and
process-local cache pointer fields; raw restored states and wake ticks exact.
Three default training seeds match initial state, full cortex, full SLL,
RNG, clock, training metrics and native free receipt across checkouts.
Full raw posttraining hashes differ across processes (not hidden or labeled
equal); all three within-owner restores are exact on each checkout. No
experimental scope in these parity runs.

Selected CPU gate plus all CAM tests: **3,147 passed, 8 skipped, 15 subtests passed**
(246 selected entries, 278.19 s); ten new Phase X tests, 260 CAM total.
The focused actual ordered-mode control confirms consistent and angle-control
preparation use exactly the same chosen answer query from the same
anchor, different physical prep input at equal angle, actual raw-native
surface receipt, and exact rollback. Factorization tests distinguish signed
cancellation from low-rank unsigned structure, missing directions, family
exclusion, fresh-data isolation, and ordered probe admission.
Separate NightLab/native-generation seam: **1,007 passed** (81.75 s; not
additive as unique tests). Python compilation and diff whitespace check pass.

## C. Three-seed results

Seeds 17/31/53. Runtime source SHA256
`9d73f33bf718ac6175c1f7a4a12c768a236f9a3465f5a22ef7384278c075e8c5`.
Common old training: 164/158/152 ticks, 43/43/44 native updates. Native CE
pilot and all three contrastive second-wave arms exactly match 228/230/216
ticks per seed, every observed preparation interval/start tick and each
chronological token frame. Total actual second-wave training 2,022 ticks
over nine arm/seed trials (excluding pilots and old training).

| Training mode | Updates 17 / 31 / 53 (of 68 each) | Chosen query differs from native pole (of 72) | Prep differs from chosen query (of 72) |
|---|---:|---:|---:|
| Native | 56 / 56 / 56 | 0 | 0 |
| Consistent ordered | 55 / 57 / 50 | 72 | 0 |
| Ordered prep-angle | 54 / 57 / 55 | 72 | 72 |

**504 independent native free rollouts, 1,368 physical reference-prefix
distributions**, all 1,368 exact raw native-logit reconstructions, of which
1,336 distributions eventful. Evaluation cost 6,532 physical ticks. Every
fresh conditional fork in every arm/inference mode is jointly eventful:
72/72. All exact runtime, source, tick and protected owner restoration
checks passed. [Complete compressed raw JSON receipt](cam_phase10_direction_coherence_2026-12-27.json.gz)
(decompressed SHA256
`96aa4b77a59670c74d089a06d15f8625d1da7954496ae1bf9c92f461294693ad`).
Use `gzip -dc docs/archive/cam_phase10_direction_coherence_2026-12-27.json.gz > phase10.json`
or Python's `gzip.open`. The 21 MiB raw receipt includes all actual signed
difference arrays, stage-level family cosine matrices, LOFO and fresh
scores, SVD/sign controls, actual raw conditional evidence and free case
receipts. Fields: `fixtures[].arms.*.training`,
`.evaluation.results.*.signed_differences/geometry/conditional/free`.

### Exact context collision versus weak signed alignment

Fresh direction positives in the table are **positive/scoreable/declared**
according to the detached training-only mean direction. Every fresh fork
was eventful, so the zero-score coverage under native/native is exact
direction collapse, not missing physiology or an excluded family.
Primary matched training/inference combinations:

| Stage | Native/native positive / scored / 12 | Consistent/consistent | Prep-angle/prep-angle |
|---|---:|---:|---:|
| Raw sensory | 12 / 12 / 12 | 12 / 12 / 12 | 12 / 12 / 12 |
| Native CA3 pole | 6 / 6 / 12 | 9 / 12 / 12 | 9 / 12 / 12 |
| Actual preparation input | 6 / 6 / 12 | 6 / 12 / 12 | 9 / 12 / 12 |
| Actual chosen answer query | 6 / 6 / 12 | 6 / 12 / 12 | 6 / 12 / 12 |
| Pre-codec Mesh mix | 6 / 6 / 12 | 9 / 12 / 12 | 5 / 12 / 12 |
| Actual post-codec Mesh token input | 6 / 6 / 12 | 10 / 12 / 12 | 5 / 12 / 12 |
| Native decoder coordinates | 6 / 6 / 12 | **12 / 12 / 12** | 10 / 12 / 12 |
| Actual logits | 5 / 6 / 12 | 9 / 12 / 12 | 11 / 12 / 12 |

Native-trained/native-evaluated six fresh exact CA3 collisions persist
through actual token input, decoder coordinates and full logits (6/12
at every stage). On the same trained anchor, both ordered inference modes
retain the six upstream CA3 collisions but remove all exact downstream
query/decoder/logit collisions. After either ordered training arm, no
fresh exact CA3 collisions remain; even native inference with
consistent-trained weights has 12/12 nonzero CA3/decoder differences
and 12/12 positive decoder projections. Thus the representation shift is
not just a post-training ordered inference effect; it is associated with
the actual matched training trajectory. This is causal evidence on the
synthetic fixture's treatment, not a proof of learned semantic roles.

**Matched-intersection caution:** among the six fresh pairs with scoreable
decoder directions in every primary arm, positive counts are 6/6 native,
6/6 consistent and 5/6 prep-angle. Ordered increases **coverage** and
correctly oriented unconditional counts, not superiority on the original
already-separated six. The previously collapsed six become positive
decoder projections in the consistent arm. Under the native-trained
anchor, ordered/angle inference breaks alias too, but fresh positive
decoder directions are 8/12 for each; on common six they are both 6/6.
The raw/source-level direction is shared across all arms (mean training
resultant .6954, raw top SVD energy .9865, 12/12 positive fresh
projections); high raw common orientation does not imply preservation
through the native chain.

### Bounded factorization and actual native decision alignment

| Training / inference | Mean train decoder resultant (3 seeds) | Decoder SVD top energy | Fresh mean positive-axis cosine (scoreable only) | SVD-oriented fresh positive / scoreable | Positive actual d·w / 12 | Mean actual cos(d,w), nonzero |
|---|---:|---:|---:|---:|---:|---:|
| Native / native | .4399 | .4283 | .5644 | 6/6 | 5 | .0481 |
| Native / consistent | .3437 | .3399 | .0616 | 9/12 | 6 | .0164 |
| Native / prep-angle | .3718 | .3297 | .0404 | 8/12 | 9 | .0458 |
| Consistent / native | .3604 | .3223 | .2374 | 12/12 | 6 | .0045 |
| Consistent / consistent | .3347 | .3027 | .1484 | 10/12 | 5 | .0023 |
| Prep-angle / prep-angle | .3380 | .2866 | .0957 | 7/12 | 2 | -.0378 |

The signed mean-axis 12/12 ordered result does **not** make the actual
readout direction sign-correct or high-confidence. Actual native
projection alignment is weak (consistent/consistent mean cosine .0023,
5/12 positive d·w, mean signed margin sum −.0150). For
consistent-trained/native-evaluated, coherent 12/12 but actual mean signed
margin sum −.0001. Native/native positive d·w 5/12 includes six exact
zero directions, so do not equate 5/12 with a calibrated sign error rate
on 12 nonzero vectors. Neither condition passes both desired signs or
both full-vocab margins on any fresh pair. SVD energy measures an
unsigned low-rank axis; its oriented 10/12 is weaker than mean-axis
12/12, and no fit is used as a decision rule. **Directional availability
and geometry are not semantic decision alignment.**

On the same native-trained anchors compare consistent versus prep-angle
inference for 96 individual conditional prompt/fork captures. Raw and
selected native pole digests exactly equal 96/96, **chosen answer query
equal 96/96**; actual preparation input equal 0/96. Downstream pre-codec
mix equal 66/96, actual post-codec token input equal 67/96, raw full
logits equal 0/96. These are independent actual single-path trajectories
from the same anchor, identical prompt/chosen query and different
explicit physical preparation; the subsequent physical state is allowed
to evolve. This localizes an effect of physical preparation on the final
logits at matched initial state without pretending the pretarget states
are identical.

### Independent free output remains limiting

| Training / inference | Old trained individual exact+EOS (of 24) | New trained first-form exact (of 36) | Fresh individual exact (of 24) | Fresh paired free both eventful / correct (of 12) |
|---|---:|---:|---:|---:|
| Native / native | 2 | 4 | 3 | 3 / 0 |
| Native / consistent | 1 | 2 | 2 | 2 / 0 |
| Native / prep-angle | 1 | 2 | 2 | 2 / 0 |
| Consistent / native | 1 | 2 | 2 | 3 / 0 |
| Consistent / consistent | 0 | 2 | 2 | 2 / 0 |
| Prep-angle / prep-angle | 0 | 3 | 2 | 2 / 0 |

All 72 fresh conditional pairs have **0/72 both opposite EOS signs,
0/72 both full-vocabulary target margins positive**. Out of 72 fresh
free pairs, only 14/72 reach both actual eventful forks; 0/72 both exact
and 0/72 opposite free signs. Every fresh exact case is a short member
of either x-fresh-1 (`dendrites`) or x-fresh-2
(`predictions bottom-up`), not a completed GO response. Raw literal
outputs and finish reasons are recorded, not reconstructed from
conditional metrics. On training probes consistent/consistent has
2/36 conditional opposite signs but 0/36 joint full-vocabulary margins,
one real free opposite-sign opportunity of 18 pairs and 0 both-correct.
No policy promoted, and old trained-family free counts are descriptive;
Phase X did not remeasure a positive independent old baseline before
these treatments and cannot claim old retention.

## Next decision

The measured exact CA3 collapse can be relieved and a train-only shared
direction carried across all twelve fresh cases. Yet actual EOS/continuation
columns are almost orthogonal to that direction or wrong-signed. A sensible
next controlled phase is **native credit-direction alignment**, learning
a family-balanced shared signed feature direction from TRAIN only while
keeping inference target-blind, then testing a bounded training-only local
synaptic credit adjustment that addresses actual competing columns and
guards old positive-prefix margins. Compare to direction rotations and
ordinary CE with equal physical exposure; independently test new families
and positive old-knowledge baselines, distinguish frozen feasibility from
actual native free speech. Do not feed fitted axis into output logits or
deploy any auxiliary decoder. No increase of residual gain alone is
justified by these results.
