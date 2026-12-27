# CAM Phase XII — protected pair-midpoint balance credit

**Status: synthetic native scientific diagnostic; no G3 admission, production activation, external decoder installation or main change.** Phase XI moved the actual native EOS/CONTINUE columns toward a train-only protected shared direction, but across every fresh jointly eventful pair the weaker canonical margin remained nonpositive. A common-center offset dominated contrast even where d·w was positive.

## A. Local geometry

Let x_s and x_g be actual native decoder coordinates on opposing legal
same-prefix STOP/GO contexts, and w = W_EOS − W_cont the corresponding
canonical native column difference. With signed margins a=x_s·w and
b=−x_g·w,

```
d = x_s − x_g,    c = (x_s + x_g)/2
s = d·w = a+b,   h = c·w = (a−b)/2
min(a,b) = s/2 − |h|
```

This is exact for a shared linear readout without adding a bias. Achieving
both pairwise raw margins at least m requires s/2≥m and |h|≤s/2−m;
it is not sufficient for the actual full-vocabulary winners or free
prefix reach. Phase XII explicitly targets the offset rather than indiscriminately
increasing contrast or injecting a fixed EOS score.

Use the same prospective Phase XI training-only actual pair capture and
old-training span Q at the exact old receiver, now retaining **both**
individual observed coordinates, not only their midpoint. At a real observed
supervised fork event, combine actual current read x with the cached
opposite *genuine training-only* observed read p:
```
c_live = (x+p)/2
d_live = y (x-p)   where y=+1 STOP, −1 GO
d_ref = x_s,ref − x_g,ref
P = I − QQ^T
```
These are **mixed-time** paired coordinates, not simultaneous live
measurements and not the posttraining heldout pair. Retain the frozen reference
contrast as well. Let R be the orthonormal span of the nondegenerate projected
reference and mixed contrasts P d_ref and P d_live. It lies in Q's free
complement. The midpoint balancing direction is
```
u_b = (I−RR^T) P c_live / max(1, ||c_live||)
```
Project again into Q complement for numerical guard. The free component
magnitude is *not* amplified to one when very small. Thus Q^T u_b=0,
d_ref·u_b=0, d_live·u_b=0, and c_live·u_b≥0 (within floating numerical
tolerance). If the free component or matched null direction is degenerate,
abstain. For current real W, h_live=c_live·w. Request local rank-two credit
```
alpha_b = tanh(h_live / T_b)
eta_b = eta lambda_b |alpha_b| min(1,||x||)
eta_b <= |h_live| / (2 c_live·u_b), if the lever is positive
v = −sign(h_live) eta_b u_b
Delta_b = v (onehot_EOS−onehot_cont)^T
```
with lambda_b=.5, T_b=.5. The bounded log-cosh offset penalty derivative
motivates the tanh; the projected per-event update is a local heuristic
not BPTT or a global pair loss. Since this rank-two request changes w by
2v, its standalone requested change obeys offset-reduction direction
without crossing zero and leaves the two protected contrasts unchanged.
This says nothing about total actual update including ordinary CE,
the existing fork contrast and shared-axis credit, or future feature
drift; measure those separately. A same-norm rotated null projects a
deterministic cyclic shift into the same free complement, additionally
orthogonal to u_b (thus c_live), and uses exactly the same scalar rule
without claiming two evolving trajectories have equal gate amplitudes.

No fixed bias, midpoint, axis or hidden target is consumed by inference.
All real forward/full-vocabulary logits and native cortex/Mesh transpose
learning are unchanged at the scope entry. Only the exact owned eventful
projector update is augmented. The existing per-step native SGD norm
cap, final rounded radius 2 displacement cap, and actual protected Q drift
cap 1e-5 still apply to the **combined** source-dtype rounded update,
using the existing conservative line clipping/backtracking. Other native
plasticity remains active. Per-event receipt separates requested shared-
axis and midpoint components, mixed/reference contrast and offset
effects, actual combined effects, gate, clipping, and actual applied
projector displacement. No claim of separate rounded component
decomposition or protected native-speech equivalence.

## B. Prospective frozen geometry check

For reference pair fixed d_ref and midpoint c_ref, with P and exact
contrast preservation, let c_free be the projection of c_ref into Q
complement and perpendicular to P d_ref. A necessary upper bound on
the change of the frozen offset within the declared final Frobenius
radius rho is
```
|Delta h_ref| <= sqrt(2) rho ||c_free||.
```
Separately, if s_ref < 2m, no midpoint-only update preserving s_ref
can make both margins ≥m. For pairs not ruled out by the contrast,
compare needed offset reduction max(0, |h_ref| − (s_ref/2−m))
to the bound. Phase XII reports a diagnostic sensitivity at m=.05 and
rho=2 on training pairs at the pretraining anchor. It does not claim
joint feasibility, or impossibility of changing representations or
contrast in subsequent native training. The diagnostic is not used
to select a policy.

## C. Preregistered actual study

Same common old native Phase VI training and Phase XI prospective old
anchor/ordered readout calibration, actual physically matched new
counterbalanced training inventory. Prior observed old TRAIN rows only
build Q; the old model-unseen old prompts are evaluated independently,
never in calibration or new wave, but not unseen to the broader research.
Four newly declared fresh prompt combinations have not appeared in earlier
phases; shared tiny lexical vocabulary. All four arms are protected,
same supervised local fork error and same real event window schedule:
protected base; protected aligned (Phase XI); combined aligned+midpoint;
combined aligned+rotated midpoint null. Same final/per-step limits;
combined versus aligned tests incremental balance and true versus rotated
tests directional specificity, not a pure balance-only comparison. Exact
prep and all actual token-frame IDs require equality; event/update counts
remain outcomes. Each new train/old/fresh evaluation is restored to the
exact current trained anchor. Actual native conditional reference-prefix
measurement is separate from native free generation. Evaluate old trained
and old model-unseen baseline/after same inference policy with paired
individual preservation, losses, gains, availability and actual full-
vocab position margins. Positive pretraining baseline required for
retention inference, not replaced by mere frozen response stability.

Reproduce:

```sh
python -m tools.probes.cam_native_phase12 --seeds 17 31 53 --out phase12.json
python -m pytest -q tests/test_cam_pair_balance.py tests/test_cam_axis_credit.py
```

Small disposable CPU fixture only, no G3 data or external decoder install.

## Default no-scope parity against Phase XI

[Raw and projected receipts](cam_phase12_default_parity_2026-12-27.json).
Three default inference seeds: 27/33 raw digests match; all 33/33 under
the established explicit projection excluding generation wall latency
and process-local cache pointer fields, including exact raw restored
states and wake ticks. Three default training seeds match initial
state, full cortex, full SLL, RNG, clock, training metrics and native
free receipt across checkouts. Raw full posttraining hashes differ
across processes, not hidden or labeled equal; exact full within-owner
restore 3/3 in both checkouts. No experimental axis scope in parity.

Selected CPU gate plus all CAM tests: **3,170 passed, 8 skipped, 15 subtests
passed** (248 selected entries, 254.12 s). Ten new Phase XII algebra
tests (283 CAM total), in addition to the earlier scope tests, verify
mixed/reference/Q orthogonality, equal null norm, no direct contrast
change or offset crossing on either sign/polarity, degenerate
abstention, no amplification of tiny midpoint innovation, actual
rounded combined cap, and that absent rotated control does not
falsely certify absence of frozen midpoint leverage.
Separate NightLab/native-generation seam: **1,007 passed** (77.63 s; not
additive as unique tests). Python compilation and diff whitespace check pass.

## D. Three-seed results — local midpoint correction does not yet transfer

Seeds 17/31/53. New runtime source SHA256
`63ba83a69c28474ef6ad04a03c448d62b8cba8216e76e8ac7a0ed9533abff351`.
Common old training wave 164/158/152 physical ticks and 43/43/44 native
updates. Prospective calibration exactly matches the Phase XI recipe:
12/12 eventful nonzero training pairs per seed, 11/12 positive
leave-family-out, old basis ranks 24/22/24. Every new pilot and all
four treatments match 228/230/216 physical ticks on the respective
seeds, actual preparation start/finish and all chronological
token-frame tick IDs. Actual treatment cost 2,696 ticks (excluding
old training and pilots). Evaluation cost 8,573 physical ticks,
**576 independent native free rollouts, 1,956 actual conditional
distributions**, 1,942 eventful, all 1,956 exact native-logit
recomputations; all exact anchor/source/clock and protected read-only
owner checks pass. [Complete compressed raw JSON receipt](cam_phase12_pair_balance_2026-12-27.json.gz),
decompressed SHA256
`8f01ed855286d2a979693c2458d841cb9f17dc32d01f1a766904e9d90aae29d7`.
Use `gzip -dc docs/archive/cam_phase12_pair_balance_2026-12-27.json.gz > phase12.json`
or Python's `gzip.open`. Raw 18 MiB JSON includes actual training
calibration features, per-event offset and contrast/protection
receipt, original and rotated norm/dots, independent conditional
and free outputs. Key fields: `fixtures[].baseline.calibration`,
`.frozen_offset_bounds`, `.arms.*.training.axis.rows[].balance`,
`.evaluation.conditional/free/old`, `.retention`.

### A. Prospective frozen bounds identify the need for joint corrections

On all 36 actually observed reference TRAIN forks before the second
wave, 30/36 have preserved separation s<2m at m=.05. On 22/36
the needed midpoint reduction exceeds even the independent radius-2
frozen old-protected, contrast-preserving support bound (this is a
separate test, not added to the 30); union **35/36** ruled out by at
least one necessary condition. Only 1/36 is not ruled out; that is
not proof of feasibility. Mean |h_ref|=1.80641, s_ref=.01047;
mean support upper bound on midpoint reduction 1.53203. A strictly
midpoint-only method at fixed separation cannot solve the majority
in that declared frozen geometry. The actual combined treatment is
not constrained to preserve the entire training trajectory's
separation: original CE, shared-axis update and native feature
plasticity remain enabled. Do not equate this local necessary bound
with a global impossibility of learning.

### B. The actual owned synaptic credit has the intended local effect

| Protected training arm | Native updates 17/31/53 (of 68 per seed) | Nonzero projector steps | Nonzero balance requests with actual nonzero step (of 72 fork targets) | Final actual displacement range | Max protected drift |
|---|---:|---:|---:|---:|---:|
| Base | 57/55/55 | 167 | 0 | 1.98026–2.00000 | 3.440e-7 |
| Aligned | 58/55/57 | 170 | 0 | 1.99999994–2.00000 | 3.646e-7 |
| Combined midpoint | 58/55/57 | 170 | 64 | 1.99999999–2.00000 | 3.382e-7 |
| Combined rotated midpoint | 58/56/56 | 170 | 65 | 1.99856–2.00000 | 3.311e-7 |

All actual rounded step caps and final radius <=2 pass (display
rounding above), old protected drift <=1e-5. Base, aligned controls
reproduce Phase XI training updates, budgets and prior trained
retention results. Combined true midpoint has 22/21/21 actual
nonzero balance requests versus 22/22/21 in rotated. True requested
balance Frobenius norm sum 2.52647; rotated 2.59935. After recorded
scalar clipping 2.18985 and 2.27939 respectively (not claims of
separate rounded component norms). True has no larger request dose.
The largest standalone requested reference contrast effect is 1.82e-17,
mixed contrast effect 5.48e-17, in 64 true events. Mean standalone
requested absolute mixed offset reduction .031435; rotated is
numerically zero by construction. Thus the balancing component is
indeed a protected local correction and not an inference trick.

For actual **total combined** rounded projector updates, compare all
observed calibrated fork slots and the 62 jointly observed training
slots common to all arms:

| Arm | Observed mixed events | Mean actual mixed abs(h) reduction (all observed) | Mean actual reduction (common 62) | Mean actual reference abs(h) reduction (common 62) |
|---|---:|---:|---:|---:|
| Protected | 63 | .05319 | .04859 | .02363 |
| Aligned | 64 | .04850 | .03907 | .02052 |
| Combined midpoint | 64 | **.06835** | **.06263** | **.04461** |
| Combined rotated | 65 | .04794 | .03773 | .01958 |

The real local total update reduces absolute mixed offset more in the
true balance arm, even on common event slots, compared with aligned
and matched-norm rotated controls. The true arm has 31/64 individually
decreasing mixed offsets, versus 32/65 rotated: the effect is on the
size of average reductions, not uniformly more successful steps.
Actual mixed per-slot feature states and weights may differ between
arms after learning; this is a matched-slot, not same-state
counterfactual learning comparison. Total update can and does change
contrast (true mean actual mixed s change .21096; rotated .21687);
only the specific balance component preserves the reference/mixed
contrast, not ordinary shared-axis/base credit or evolving features.
Actual protected span drift is not full neural retention.

### C. The local reduction transfers weakly on TRAIN, not on fresh pairs

For actual conditional native paired distributions after training,
now both prompts independently observed from the exact trained
anchor (not mixed-time). Both conditional events present for all
36 TRAIN and 12 fresh pairs in three arms, 33/36 TRAIN and 11/12
fresh in rotated. Report identical common eventful intersections:
33 train and 11 fresh pair/seed instances.

| Arm | TRAIN mean abs(h) (common 33) | TRAIN mean weaker canonical margin | Fresh mean abs(h) (common 11) | Fresh mean weaker canonical margin | Fresh mean s |
|---|---:|---:|---:|---:|---:|
| Protected | 1.79886 | −1.76973 | 1.83855 | −1.82795 | .02120 |
| Aligned | 1.68081 | −1.63683 | 1.74673 | −1.73772 | .01801 |
| Combined midpoint | **1.61631** | **−1.58482** | 1.74299 | −1.72413 | .03772 |
| Combined rotated | 1.63581 | −1.60655 | **1.68309** | **−1.66643** | .03333 |

On the common train geometry, true has a small advantage over
null in midpoint and weaker margins, but on fresh true is worse
than rotated on both offset and weaker margin despite slightly
better average contrast. The local mixed-state reduction is not
a reproducible advantage on fresh exact native fork states. Across
48 fresh conditional pairs 47 are jointly eventful; 0/47 opposite
actual EOS signs, 0/47 both positive full-vocab margins (one
unavailable). Across 48 fresh **free** pairs only 6/48 actually reach
both eventful fork opportunities, and 0/48 both exact+EOS. On all
observed fresh conditional cases mean s remains tiny relative to
absolute h: true .03935 vs 1.79654 (12 scored), rotated .03333 vs
1.68309 (11 scored). A weak lower local offset is still insufficient
for both contexts.

| Arm | Old trained individual free exact /24 | Old model-unseen free exact /36 | New train first-form free exact /36 | Fresh individual exact /24 |
|---|---:|---:|---:|---:|
| Protected | 3 | 2 | 2 | 2 |
| Aligned | 4 | 1 | 3 | 2 |
| Combined midpoint | 3 | 2 | 3 | 2 |
| Combined rotated | 4 | 1 | 3 | 2 |

Every fresh individual completion in all arms is the same two short
cases in seed17, literal `basal` (xii-fresh-0-stop) and
`neurons` (xii-fresh-1-stop); seed31/53 no fresh exact. No correct
GO long completion. Raw decisions, literal outputs, finish reasons and
eventless counts preserved in receipts.

### D. Old baseline and retention

Same consistent inference baseline: 3/24 previously trained exact
individual, 3/36 old model-unseen exact individual; baseline pairs
0 correct and new train probe 0/36 individual correct. All positive
old model-unseen baseline cases originate in seed17; no positive
old model-unseen baseline in seeds31/53. Every arm preserves the
three originally correct previously trained cases; aligned and
rotated gain one other old trained case, protected and true balance
gain none. On the old model-unseen baseline:

| Arm | Initially correct lost / retained (of 3) | Other successes gained | Joint eventful old-unseen legal positions /108 | Actual conditional target-margin correct lost/gained on common positions | Mean joint margin delta |
|---|---:|---:|---:|---:|---:|
| Protected | 1/2 | 0 | 105 | 7/6 | .02173 |
| Aligned | 2/1 | 0 | 105 | 8/5 | .00721 |
| Combined midpoint | 1/2 | 0 | 105 | 7/7 | .00866 |
| Combined rotated | 2/1 | 0 | 104 | 8/4 | −.00800 |

True balance matches the pure protection arm in actual retained
old unseen correct cases and is better than aligned/null on that
tiny concentrated sample, but is not comprehensive retention
or independent old-domain evidence. The conditional target margin
mean does not make the baseline cases that were already wrong
into retained knowledge. In rotated, one previously eventful
old-unseen legal position becomes unavailable (three new become
eventful). Other arms preserve baseline old-unseen availability
and gain three. Literal output and actual paired old case
comparisons are in each arm's retention receipt.

## Next decision — joint constrained pair correction

The measured local midpoint mechanism reduces the *intended* local
offset more than the matched null while preserving its directly
requested contrast component. Yet the prospective bound rules out
35/36 reference pairs for pure midpoint-only correction within
the stated protected reference geometry, and the actual fresh
conditional/free comparison fails to transfer. Do not turn up the
offset gain or deploy a static EOS bias. The next controlled study
should solve both signed pair margin deficits **jointly** in the
protected complement (two-row Gram, minimum-norm local update,
explicit infeasibility support, actual per-step budget and
matched rotation/null). If the two-row constraints conflict with
old-span protection or radius, expose the residual deficit rather
than hiding it with a cutoff. Compare actual eventual projector
updates, fresh full-vocabulary and free output, and positive old
model-unseen case retention; no offline candidate installation.
