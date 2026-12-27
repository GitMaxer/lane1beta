# CAM Phase XI — prospective shared-axis local credit and protected projector updates

**Status: synthetic native scientific diagnostic; no G3, deployment, external decoder installation or main update.** Phase X found an independently projected signed direction and fewer aliases after ordered training, but native EOS/CONTINUE alignment remained weak and no fresh pair completed both answers. Phase XI tests whether a prospective, strictly training-only shared direction can change local readout learning, and whether a frozen old-feature projection reduces interference.

## A. Prospective calibration at the old exact receiver

Reproduce the common Phase VI old native learning anchor (four old families, two repetitions, actual matched windows). Before new training, exact read-only capture of both real conditional fork distributions for every one of the twelve declared new training pairs (six families × two cue forms) in existing **consistent ordered** mode. Use Phase X's family-balanced unit-difference mean:
```
d_i = x_stop,i - x_go,i
mu_f = mean(d_i / ||d_i||) over observed nonzero rows of family f
u = normalize(mean_f(mu_f))
```
The axis is explicitly zero/abstained if no signed resultant. It is not the previous posttraining Phase X axis, which would leak a future training state. For each jointly eventful calibration pair, store observed midpoint `b_i=(x_s+x_g)/2` and scale `s_i=max(.1,|d_i·u|/2)`. Missing calibration row has no directional credit. Capture actual native old training example coordinates on every legal reference position (including EOS), eventful only; Q is the orthonormal SVD span of those prior-training rows. No old heldout or fresh feature can enter calibration. Calibrated data, initial owner/source and curriculum manifest are bound; actual exact runtime restored after capture.

The old trained baseline and six old model-unseen families (prior exploratory dev/reserve prompts, never in the two training waves) are evaluated in the *same* consistent ordered policy both before and after each treatment. They are not independent untouched research domains; explicitly distinguish initially correct free cases, previously wrong new successes, conditional margin losses, and missing event coverage. Four Phase XI fresh marker/prefix/tail combinations are distinct from earlier phases and never trained or used to select policies.

## B. Scoped real event-local update, not an external decoder

The actual native forward, full-vocabulary CE and existing local fork error, cortical/mesh transpose, dendritic/hippocampal and other plasticity remain normal. Only the local SGD **projector** synaptic update is intercepted in an exact, training-only disposable scope after the latest genuine forward receipt. Default calls still execute the original native update. The scope requires registered vocab unchanged, exact source and calibration anchor, admitted train manifest, actual chronological eventful fork-credit receipt and one use per position, native CPU floating SGD without decay, bounded matrix size. It refuses evaluation and cannot synthesize a credit update on eventless/gated learning.

Let `x=decoder_input(last_features)`, `e` be the native full error **after** ordinary supervised contrastive credit, `eta` actual native learning gain, and `P=I-QQ^T` for protected arms (identity for base). The reference local request is `D0=eta x e^T`. Protected base proposal is `D_base=eta(Px)e^T`. For an actual supervised STOP/GO match, the canonical continuation column c is declared by the training pair; no label enters the forward. For sign `y=+1` STOP or `-1` GO, use current native actual pair margin and input eligibility:
```
m_actual = y (z_EOS - z_c)
alpha = sigmoid((.15 - m_actual)/.5)
g = clip(y (x-b_i)·u/s_i, 0, 1)
D_aux = eta lambda alpha g min(1,||x||) a (onehot_EOS-onehot_c)^T
```
where lambda=.5, `a=Pu` in the aligned arm. This is a bounded local **heuristic directional eligibility**, not claimed to be the exact gradient of the current single-example loss. Both supervised sides reinforce the same STOP−GO direction, but only at a physical observed event whose signed centered activation supports it. The canonical pair contrast here is distinct from the original STOP error against the strongest actual non-EOS. The latter remains intact. No score, axis, class prior or target mask is installed at inference.

The rotated control projects a deterministic cyclic rotation into Q's complement and then orthogonalizes to a, rescaling to exactly ||a||; an unavailable/degenerate direction abstains. It uses the same scalar gate rule, norm budget and raw margins from its own actual trajectory. Actual gate/amplitude can differ as trajectories diverge; compare observed dose, not assumed equal synthetic updates.

All four experimental arms have a common per-step bound `||D_actual||_F <= ||D0||_F`, final displacement bound `||W_new-W_anchor||_F <= 2` and protected arms additionally `||Q^T(W_new-W_anchor)||_F<=10^-5`. Compute proposed floating rank-one updates, clip along their line to the step cap and final displacement ball (quadratic root), with a conservative relative rounding guard (10^-5), then check after source-dtype rounding, backtrack if necessary or leave projector unchanged. Verify exact actual final displacement, old-span drift and applied step norm. A zero projector step is separate from the native eventful SLL update counter (other native local components may still update). Q only protects frozen old coordinates' projector responses, **not** live old cortical/Mesh dynamics, episodic memory, or retention. No external weights reset/overwrite; the only mutation is this same owned local projector teaching path over actual observed native events.

## C. Preregistered experimental arms and clock equality

All arms use ordered consistent native preparation with all-legal fork credit gain .5, margin .15, temperature .5, identical new 12 pair inventory, supervised labels, physical target positions and common initial old anchor. Observe a native CE pilot with recovery cap one, restore, then rebind its window schedule to the actual consistent manifest. The common per-step and final-wave bounds apply to **all** arms (the capped base is not an uncapped original learner). Four arms: base (no protection/auxiliary), protected (Q projection only), aligned (Q projection and shared axis), rotated (Q projection and matched-norm rotated axis). The actual total training ticks, prep intervals/start ticks and all token-frame tick IDs must match. Eventfulness, updates and actual gate are outcomes.

Measure prospective baseline, then each independently restored treatment: conditional physical reference-prefix distributions on all training and new fresh families; actual native projected pair margins, full-vocabulary margins, fixed calibrated axis projections of evolving features and actual EOS-minus-continuation weight columns, and independent free exact+EOS on six first-form training pairs, four fresh pairs, four old trained pairs and six prior-model-unseen old pairs. For old cases, measure the actual full legal conditional position target margins before/after and compare only jointly eventful positions; no fabricated eventless score. Native top-1 free results remain separate from reference-prefix localization; old unseen never enters Q or the axis. No G3 or retention acceptance claim.

Reproduce:

```sh
python -m tools.probes.cam_native_phase11 --seeds 17 31 53 --out phase11.json
python -m pytest -q tests/test_cam_axis_credit.py
```

All data are tiny synthetic fixture material. Complete receipts include calibration raw old feature rows and axis, protected basis, actual paired midpoint and scale, per-event native cap/auxiliary/gate/margin and post-rounding displacement/protection verification; retained old raw output and conditional margins; new free raw output.

## Default no-scope parity against Phase X

[Raw and projected receipts](cam_phase11_default_parity_2026-12-27.json).
Three default inference seeds: 27/33 raw digests match; all 33/33 match
under the established explicit projection excluding generation wall latency
and process-local cache pointer fields, including exact raw restored states
and wake ticks. Three default training seeds match initial state, full
cortex, full SLL, RNG, clock, training metrics and native free receipt
across checkouts. Raw full posttraining hashes differ across processes,
not hidden or labeled equal; exact full within-owner restore 3/3 in both
checkouts. No experimental axis scope in these parity runs.

Selected CPU gate plus all CAM tests: **3,160 passed, 8 skipped, 15 subtests
passed** (247 selected entries, 262.05 s). Thirteen new focused Phase XI
tests (273 CAM total) cover actual-rounded final ball/per-step cap,
cumulative protected response drift, rotated-axis norm/orthogonality,
zero-native-step abstention, degenerate protected axis and scope guards.
Separate NightLab/native-generation seam: **1,007 passed** (91.03 s; not
additive as unique tests). Python compilation and diff whitespace check pass.

## D. Three-seed results — directional credit changes weights, not yet speech

Seeds 17/31/53. Runtime source SHA256
`4d4d408f2bb3ea642427717e2d9968c5f88d3b195ea227a7a2fa73ca4bab1b92`.
The common old wave reproduced 164/158/152 ticks and 43/43/44 native
updates. Prospective training calibration, before the new wave, has 12/12
jointly eventful nonzero training pairs per seed, leave-family-out positive
11/12 each, and training resultant .3799/.3655/.3769. Old eventful
calibration basis rank 24/22/24; projected unit-axis norms .59756/.63476/.60896
after old protection. Train-only fixed protected-axis dot with actual
EOS-minus-continuation columns on 36 training pairs begins at mean −.003855
(20/36 positive, mean cosine −.003604).

Four arms × three seeds × 68 actual declared new training targets.
Pilot and every arm have 228/230/216 physical ticks on the respective
seeds; actual preparation start/finish and every physical frame ID
match. 2,696 actual treatment physical ticks, excluding pilots and old
training. **576 independent native free rollouts, 1,956 actual physical
conditional distributions** (1,951 eventful), all 1,956 exact
native raw-logit reconstructions; total evaluation cost 8,582 physical
ticks including baseline/calibration. Exact anchor/clock/source and
read-only owner checks pass. [Complete compressed raw JSON receipt](cam_phase11_axis_credit_2026-12-27.json.gz),
decompressed SHA256 `215536e2edccac7d8101889b951d73481be1937059a91e1898a0ef59f440af39`.
Decompress with `gzip -dc docs/archive/cam_phase11_axis_credit_2026-12-27.json.gz > phase11.json`
or Python's `gzip.open`; raw 16 MiB JSON includes actual calibration,
axis/protection matrices/midpoints, every eventful native step and exact
rounded cap, all outcomes and paired old case scores. Fields:
`fixtures[].baseline.calibration`, `.arms.*.training.axis.rows`,
`.evaluation.conditional/free/old`, `.retention`.

### A. Exact budget/protected response verification

| Treatment | Native eventful updates (17 / 31 / 53) | Nonzero projector steps | Auxiliary-request events with nonzero step (of 72 fork targets) | Final actual projector displacement range | Max actual protected span drift |
|---|---:|---:|---:|---:|---:|---:|
| Capped base | 57 / 54 / 50 | 161 | 0 | 1.99999998–2.00000000 | N/A (unprotected) |
| Projected protected base | 57 / 55 / 55 | 167 | 0 | 1.98026–2.00000 | 3.440e-7 |
| Protected aligned | 58 / 55 / 57 | 170 | 39 | 1.99999994–2.00000 | 3.646e-7 |
| Protected rotated | 57 / 57 / 56 | 170 | 39 | 1.98417–2.00000 | 3.512e-7 |

All actual final Frobenius norms are strictly <=2 before decimal
display rounding; all actual per-step caps and applicable protected
drift caps pass. The base arm's own zero-dimension projection does not
claim zero drift on the common old span. Protected drift measures
`||Q^T(W-W0)||_F`, **not** total displacement. Path length (sum actual
step norms) ranges 12.89–17.69 across arms/seeds; final displacement
radius is not a path-length bound. Both auxiliary arms have 13 actual
nonzero-gated requests with real nonzero projector step per seed.
Aligned requested auxiliary norm sum .76367, rotated .76250; scalar
after line clipping .69040 and .70569 respectively (requested norm
times recorded scale, not separate source-rounded auxiliary deltas).
Thus direction rather than exposure, gross step budget or a larger
auxiliary request is a plausible explanation for the signed weight
effect; their evolving actual gates/other local states need not match.

### B. Fixed train axis reaches the actual columns; contextual decision remains unresolved

Mean fixed protected-axis dot with actual EOS-minus-canonical-
continuation column difference, at the same prospective calibration
axis in all arms (not an auxiliary output head):

| Treatment | Training fixed protected-axis dot (36 pairs) | Fresh fixed protected-axis dot (12 pairs) | Fresh fixed protected positive count | Fresh actual d·w positive count | Fresh mean actual cos(d,w) |
|---|---:|---:|---:|---:|---:|
| Capped base | −.00595 | .00858 | 8/12 | 8/12 | .03474 |
| Protected base | −.00130 | .00789 | 6/12 | 7/12 | .03377 |
| Protected aligned | **.11758** | **.12164** | **12/12** | 9/12 | .04066 |
| Protected rotated | −.01985 | −.00306 | 5/12 | 7/12 | .02840 |

At the same fixed old-anchor axis, aligned training moves the train
column differences from −.003855 before learning to +.117577
(after protection alone −.001295, rotation −.019847); fresh columns
project +.12164, 12/12 positive versus 5/12 rotated. Mean fresh fixed
protected-axis/weight cosine .07305 aligned, .00011 rotated. This is
direct evidence that the scoped **native owned synaptic updates**
caused a directional change of actual projector weights on this
fixture. It is not a fitted classifier applied to heldout inputs.
Fresh actual state-specific d·w signs improve 9/12 vs 7/12 controls,
but mean actual d·w is .07052 aligned, .10354 rotated, .07931 pure
protection: the fixed alignment effect does **not** uniformly improve
the actual contextual margin. Mean evolving fixed-axis feature
projection on fresh .09415 aligned versus .07211 rotated; the
representation is still changing.

All 36 training conditional pairs and all 12 fresh conditional pairs
for every arm are jointly eventful. Across 48 fresh pairs **0/48**
opposite actual EOS signs and 0/48 both full-vocabulary target margins
positive. Important additional decomposition using true actual
pairwise canonical margins: let `a=x_stop·w`, `b=−x_go·w`, total
`s=a+b=d·w`, and midpoint offset `h=(a−b)/2`. Then
`min(a,b)=s/2−|h|`. Every fresh pair with positive s still has
`min(a,b)<=0`. That is 8/12 capped base, 7/12 protected,
9/12 aligned and 7/12 rotated. Aligned mean s=.07052 but mean
|h|=1.72994 (rotated .10354 and 1.67943). The midpoint dominates
the pair separation even before requiring a positive full-vocab
margin or free prefix reach. This is a more specific bottleneck
than direction only; report pairwise FP64 coordinates separately
from actual native logit ranking.

### C. Free acquisition and genuinely paired old case retention

Common prospective old baseline under the same ordered inference:
3/24 previously trained individual exact+EOS, 3/36 old model-unseen
individual correct, 0 paired exact in both, and 0/36 new first-form
train probes. Baseline positive cases are short forms only: seed
17 old family-0 `neurons`, family-1 `basal`; seed31 old
family-1 `basal`. Old model-unseen positives all occur in seed17
(family-4,6,7 short responses); seeds31/53 old-unseen baseline is
zero. This is a small positive but concentrated baseline, not
general retention qualification.

| Treatment | Old trained final exact /24 (lost / gained) | Old model-unseen final exact /36 (lost / gained) | New trained probe individual exact /36 | Fresh individual exact /24 |
|---|---:|---:|---:|---:|
| Capped base | 5 (0/2) | 2 (2/1) | 3 | 4 |
| Protected base | 3 (0/0) | 2 (1/0) | 2 | 2 |
| Protected aligned | 4 (0/1) | 1 (2/0) | 3 | 4 |
| Protected rotated | 3 (0/0) | 2 (1/0) | 3 | 3 |

All arms retain all three originally correct old trained free cases
(contrast Phase IX's longer/full new training, but this is a different
bounded experimental wave and not a causal comparison across phases).
Aligned gains one other old trained response, but loses 2/3 originally
correct old model-unseen responses. Pure projection and rotated retain
2/3 old model-unseen versus aligned 1/3; base retains 1/3 and gains
one new formerly wrong model-unseen case. A good old-coordinate
projector bound does not certify actual unseen retention.

Old trained joint eventful conditional positions 70/72 each, 2 new
eventful, none lost. Actual positive-margin lost/gained counts:
base 0/9, protected 2/5, aligned 2/8, rotated 1/6. Mean old trained
joint margin delta +.04879/+.05900/+.06872/+.11486 respectively.
Old model-unseen joint eventful 105/108 each, 3 new and none lost;
margin lost/gained: 6/9, 7/6, 8/5, 7/4. Actual mean joint unseen
margin delta −.04439, +.02173, +.00721, +.02695 respectively. Thus
aligned is not a general old-model-unseen retention improvement.

Fresh individual exact counts 4/24 aligned (matching capped base),
2 protected, 3 rotated; all successes short only. For aligned:
seed17 `neurons`, `basal`, `sensory signals` (fresh-0/1/3-stop),
seed31 `basal` (fresh-1-stop), seed53 none. No correct longer
completion. Across 48 fresh free pairs, 11/48 actually reach eventful
forks on both sides; no opposite free signs and 0/48 both exact+EOS.
All literal outputs and canonical token/finish receipts are preserved.
Conditional evidence is not substituted for free output.

## Next decision

A training-only common direction can measurably influence the actual
native competing columns while respecting a stringent frozen old-coordinate
drift constraint. It does not establish a production policy or superior
unseen retention. The next principal bottleneck is **midpoint/decision
offset**: for paired context features, s/2 is too small relative to |h|.
Analyze native train-only midpoint and signed contrast decomposition,
then test a bounded **paired-margin balance local credit** that reduces
offset in the protected complement without static EOS biases or output
masks, compared to equivalent ordinary credit and directional controls.
Preregister independent fresh and genuinely positive old baseline cases;
track full-vocabulary correctness and independent free exact+EOS, not just
a greater projection or lower loss. Evaluate old model-unseen retention
before any proposed transfer. No G3 or main alteration.
