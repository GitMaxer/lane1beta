# CAM Phase XIII — protected two-row native joint credit with residual certificates

**Status: synthetic native scientific diagnostic; no G3 admission, external decoder installation, production activation or main change.** Phase XII verified a local midpoint correction at almost zero direct contrast leakage, but prospective frozen bounds ruled out 35/36 pairs for pure midpoint-only within the stated geometry; local improvements did not transfer to correct free STOP/GO. Phase XIII solves both canonical pair deficits simultaneously, rather than increasing offset/contrast gains independently.

## A. Two inequalities and their conditional minimum-norm solution

For a declared opposite supervised training fork, take the live observed
native decoder read x and the **cached actual observed opposite TRAIN read**
p from the prospective exact receiver. Define x_s,x_g using their legal
STOP/GO roles. This is **mixed-time** paired geometry, not simultaneous
capture. No fresh/old unseen feature enters calibration or the request.

Let w=W_EOS−W_cont, Q the orthonormal span of the old TRAIN observed
legal-position coordinates, P=I−QQ^T. The native CE plus existing local
supervised fork error remains intact and its unrounded projected SGD
projector base request is D_base=eta(Px)e^T. Construct the *hypothetical,
not separately installed* projected-base pair weights
w_b=w+D_base[:,EOS]−D_base[:,cont]. Define the two signed native feature
rows and residual deficits
```
A0 = [x_s^T; -x_g^T]
A = A0 P
b = m * [1,1]^T - A0 w_b
m = .05
```
A difference correction z (in the old protected complement) changes the
two mixed pairwise margins by A z. Use equal/opposite real projector
column halves Delta_EOS=z/2 and Delta_cont=−z/2, so the auxiliary
Frobenius norm is ||z||/sqrt(2). This is a linear inequality problem
on the existing native local synapses, not an external decoder,
changed forward or constant EOS bias.

First attempt the minimum Euclidean norm correction satisfying A z≥b.
Use its constrained Gram G=A A^T (only 2×2). Enumerate KKT active sets:
empty (z=0); singleton i (z=a_i b_i/||a_i||², lambda_i≥0);
both (G lambda=b, z=A^T lambda, lambda≥0). Verify numerical primal
slacks, nonnegative dual, stationarity and complementarity. A verified
KKT candidate supplies a numerical minimum-norm solution to that
declared mixed-time problem. A rank-ambiguous solve abstains unless
a valid single/empty active set suffices; missing candidate is not an
unbounded infeasibility claim.

The auxiliary radius is R=sqrt(2)*.5*||D0||_F, where D0 is the actual
unprotected native SGD request at this observed event. If the full
minimum is unavailable or outside R, solve for least uniform nonnegative
slack t such that A z≥b−t·1, ||z||≤R. A numerical bisection over t uses
the verified active-set solver; t=max(0,max b) with z=0 is always
feasible. Report the **actual feasible slack upper bound** max(0,max(b−Az))
and independent lower bound, not an unconditional exact optimum. For
every nonnegative simplex coefficient vector lambda, Cauchy–Schwarz gives
```
t >= lambda·b - R ||A^T lambda||
```
so positive guarded lower bound certifies that full mixed pair margins
are incompatible with the auxiliary radius. A bounded one-dimensional
search over lambda=(p,1−p) returns explicit evaluable coefficients,
weighted deficit, support and numerical guard. Search failure or gap
without positive witness remains inconclusive. Record upper/lower
slack, gap, active coefficients, KKT residual/tolerance and norm.

The matched null rotates the requested solution in Q's free complement
and removes both signed constraint directions, with the same norm;
verify its actual A z is numerically zero. If such a direction is
degenerate/unavailable, both treatments abstain. Same numerical
solver/scalar budget on each evolving actual trajectory; requested
norm can vary as training states diverge.

## B. Native execution and limitations

Only the exact eventful registered owner inside the existing
training-only fork/projector scope can request this auxiliary correction.
The raw forward, original CE/contrast error, single-use supervised
receipt, cortical/Mesh transpose credit and other native learning are
unchanged. No cached partner, Q, axis or target is used at inference.
The combined native projector proposal (base + auxiliary) still has
the same actual rounded per-step native norm cap, final radius 2
displacement and old-coordinate bound 1e-5. The existing clipping and
backtracking verify the source-dtype rounded final actual update.
The two-row solution is a verified **auxiliary request relative to
the unrounded protected base proposal**, not claimed to be the
minimum-norm solution of the final rounded combined update with all
other columns, the final wave ball, or future drifting features.
Report the solver-predicted mixed canonical margins, actual native
pre-update margins, actual rounded post-update margins and remaining
deficit separately. The complete vocabulary, correct actual free
prefix, and trained-family/heldout response are separate requirements.

Also diagnose each prospective **frozen TRAIN pair individually** at
old anchor using a deliberately optimistic delta_w radius sqrt(2)*2
(corresponding to a projector two-column displacement radius 2 in
the protected complement). This is not a joint simultaneous
all-pair/full-vocabulary solution or native plan. Positive support
witness rules out that individual pair within this frozen protected
ball, not learning with changed neural features. No candidate install.

## C. Preregistered experimental design

Same common old native Phase VI training and Phase XI/XII prospective
training-only pair calibration (old TRAIN protected basis). Same twelve
counterbalanced new training forks and 68 target positions. Four
protected arms: projected base, previous combined aligned+midpoint
(Phase XII), joint request, joint-matched rotated null. Each uses
existing consistent ordered training/inference route, same supervised
original CE/contrast and matched actual preparation/frame schedule
from a native CE pilot. Joint modes do not add the separate
shared-axis/midpoint term on top of the solver. All source-dtype
bounds remain mandatory; comparison separates correction from
underlying native base but not all downstream evolving plasticity.
Four fresh marker/prefix/tail combinations never used in either
training wave or earlier phases; same small vocabulary. Old model-unseen
previous exploratory families are not training/axis/basis data; old
baseline measured prospectively with same policy. Independent free
rollouts, actual conditional pair evaluations and old per-case loss/
gain/availability remain distinct. No reserve selection or deployment.

Reproduce:

```sh
python -m tools.probes.cam_native_phase13 --seeds 17 31 53 --out phase13.json
python -m pytest -q tests/test_cam_pair_joint.py
```

All material is synthetic. Raw receipts include explicit active-set
and support certificate on each real auxiliary request, relaxation
slack bracket, predicted/actual residual, calibration and source
identity, physical data, old matched case losses and literal new
free outputs.

## Default no-scope parity against Phase XII

[Raw and projected receipts](cam_phase13_default_parity_2026-12-27.json).
Three default inference seeds: 27/33 raw digests match; all 33/33 under
the established explicit projection excluding generation wall latency
and process-local cache pointer fields, including exact raw restored
states and wake ticks. Three default training seeds match initial
state, full cortex, full SLL, RNG, clock, training metrics and native
free receipt across checkouts. Raw full posttraining hashes differ
across processes, not hidden or labeled equal; exact full within-owner
restore 3/3 in both checkouts. No experimental axis scope in parity.

Selected CPU gate plus all CAM tests: **3,181 passed, 8 skipped, 15 subtests
passed** (249 selected entries, 258.63 s). Eleven new Phase XIII tests
(294 CAM total) cover two active/single/redundant sets, conflicting rows,
radius-limited slack and zero radius, independent simplex support,
Gram-only recheck of KKT and support, degenerate/rank-ambiguous systems,
protected coordinates, equal-norm null and rounded combined cap.
Separate NightLab/native-generation seam: **1,007 passed** (78.96 s;
not additive as unique tests). Python compilation and diff whitespace check
pass.

### Additional optimistic full-native-step certificate

The separate receipt-only tool `tools/probes/cam_joint_fullstep_audit.py`
checks whether even assigning **the entire** measured native projector
step cap to the two competing columns could satisfy the mixed pair. It
uses the actual pre-update pair margins (not hypothetical base margins)
and recorded protected two-row Gram G. For an ideal exactly Q-orthogonal total update within
the native cap C, its column difference norm is at most sqrt(2) C.
Evaluate simplex lambda on pre-update deficits using
`lambda·b0 - sqrt(2) C sqrt(lambda^T G lambda)`, inflating support for
stored Gram rounding and subtracting a documented arithmetic guard.
A positive lower bound rules out both pairwise margins even under
this more generous **optimistic** ideal protected step ball, independent
of how base and auxiliary allocate the step; ignoring the final wave ball
can only loosen the necessary bound. The stored projected Gram cannot
certify near-boundary effects of allowed numerical Q drift or source rounding. No claim of feasibility from its
failure. This posthoc diagnostic uses only stored actual train-step
receipts and does not change policy or look at fresh outcomes to fit.
It is separately executable/verified:
```sh
python -m tools.probes.cam_joint_fullstep_audit phase13.json --out fullstep.json
```
One additional focused test on the stored-Gram support audit passed
after the full selected CPU gate (12 focused Phase XIII tests now;
the earlier 3,181 gate count is retained rather than inflated).

## D. Three-seed results — local feasibility and actual cap are distinct

Seeds 17/31/53. New runtime source SHA256
`48a3efd41a98a9de3bc737cec4bd6a4c6123c545e372cee050a0f0b74b5a5f1b`.
Common old native training wave 164/158/152 physical ticks and 43/43/44 native
updates. Prospective calibration exactly matches the Phase XI/XII
recipe (12/12 jointly eventful nonzero training pairs per seed,
11/12 positive LOFO, protected old TRAIN ranks 24/22/24). Each pilot
and the four arms match 228/230/216 physical ticks on the respective
seeds, all actual preparation start/finish and chronological target
frame IDs. Actual treatment 2,696 ticks (excluding pilots and old
training). **576 independent native free rollouts, 1,980 actual
conditional distributions** (1,950 eventful), all 1,980 exact native
raw-logit recomputations; total evaluation 8,635 physical ticks.
Exact anchor/clock/source and protected read-only learned owner
checks pass. [Complete compressed raw JSON receipt](cam_phase13_joint_credit_2026-12-27.json.gz),
decompressed SHA256 `6b8d9c2cccecf0fa715500459be7fad89bf604f997313106616a5bde0c2931f4`.
Use `gzip -dc docs/archive/cam_phase13_joint_credit_2026-12-27.json.gz > phase13.json`
or Python's `gzip.open`; raw 19 MiB JSON includes actual calibration,
physical/credit receipts, every active-set/Gram/support certificate,
post-rounding residual and native literal responses. Fields:
`fixtures[].frozen_joint_bounds`, `.arms.*.training.axis.rows[].joint`,
`.evaluation.conditional/free/old`, `.retention`.

### A. Frozen individual feasibility and true native budget

At prospective frozen TRAIN coordinates, optimistic two-column
protected radius 2, desired canonical pairwise margin .05,
**16/36 individual pairs numerically feasible** with verified KKT
requests, **20/36** radius-incompatible by positive independent
support witness. Mean optimum residual slack lower/upper bounds
.50508413/.50508413 (rounded). Contrast XII's fixed-separation
midpoint-only necessary bounds ruling out 35/36; allowing both
constraints to change enlarges individually feasible geometry.
It still does not establish a simultaneous 36-pair solution or
full-vocabulary feasibility, and no frozen candidate is installed.

| Protected arm | Native updates 17/31/53 (of 68) | Nonzero projector steps | Nonzero joint requests applied at nonzero actual step | Final displacement range | Max Q drift |
|---|---:|---:|---:|---:|---:|
| Base | 57/55/55 | 167 | 0 | 1.98026–2.00000 | 3.440e-7 |
| Combined midpoint | 58/55/57 | 170 | 0 | 1.99999999–2.00000 | 3.382e-7 |
| Joint | 54/56/57 | 167 | 60 | 1.99692–2.00000 | 2.976e-7 |
| Joint rotated | 54/57/57 | 168 | 58 | 1.99993619–2.00000 | 2.996e-7 |

All actual rounded per-step native norm and final displacement bounds
verified (strict <=2 before decimal display rounding); applicable
old protected-coordinate drift much less than 1e-5. Joint request
norm sums over actual events: 15.47189 true, 14.40591 null;
scaled requested sums 9.60426 vs 9.59062 (not decomposition of actual
rounded components). Path lengths true 10.22–11.18, null 10.97–11.46,
old protected cap is final displacement, not path length.

| Local auxiliary receipt metric | Joint true (61 actual calibrated fork events) | Joint null (59 actual calibrated fork events) |
|---|---:|---:|
| Numerically full feasible auxiliary | 6 | 4 |
| Positive radius-infeasibility witness | 55 | 55 |
| Mean auxiliary optimum slack lower / upper | 1.22351383 / 1.22351383 | 1.32050409 / 1.32050409 |
| Max slack lower-upper gap | 5.96e-9 | 5.84e-9 |
| Both mixed canonical margins ≥.05 before / chosen request / actual rounded after | 0 / 6 / 3 | 0 / 1 / 1 |
| Mean worst residual pre / projected base / chosen predicted / actual rounded | 1.68414 / 1.51138 / 1.22351 / 1.43950 | 1.76212 / 1.59482 / 1.59482 / 1.65166 |

All requested active-set/dual receipts rechecked independently from
stored projected Gram and coefficients: solution norm squared
lambda^T G lambda, support R sqrt(v^T G v), lower <= feasible upper
with guard. Null max absolute direct chosen-margin delta 5.90e-17.
Three of six full-feasible true auxiliary predictions survive the
actual combined native clipping at real mixed canonical pair
positions; the other three do not. None of those local mixed successes
is by itself a correct future same-prefix native pair.

Additional [optimistic full-step audit](cam_phase13_fullstep_bounds_2026-12-27.json):
on true 55/61 and null 54/59 **even the entire ideal exactly protected
native per-event step radius**, using actual pre-update pair deficits,
has a positive independent certificate of insufficient capacity for
both pairwise margins (109/120 total). Mean certified lower slack
1.09156 true / 1.19035 null. This ignores final wave radius and does not
assume base/aux allocation. Thus many local failures cannot be
explained solely by choosing half the native step for the auxiliary
solver. It is not a formal near-boundary certificate against allowed
floating protection drift; see the guarded receipt and source
geometry. Other events are not ruled out, not automatically feasible.

### B. Actual mixed-step improvement, conditional and free outcomes

On 52 jointly observed calibrated event slots common across all
four arms, actual total rounded weaker mixed canonical margin
improves by mean +.15107 protected, +.16210 previous combined
midpoint, **+.27750 joint**, +.10523 null. Mean absolute mixed
midpoint drop .04030, .05728, **.14463**, .02681 respectively.
This is meaningful improvement from the actual local update with
matched physical schedule and a rotated request control; not the
same pre-update dynamic state across evolving trajectories.
After training, actual independent conditional forks from the
exact trained receiver are all jointly eventful (36 train and
12 fresh per arm, 48 fresh total).

| Arm | Train weaker canonical margin | Fresh mean canonical separation s | Fresh mean abs(h) | Fresh weaker canonical margin |
|---|---:|---:|---:|---:|
| Protected | −1.81278 | −.00487 | 2.25150 | −2.25394 |
| Prior combined midpoint | −1.62878 | .01977 | 2.06155 | −2.05167 |
| Joint | −1.48118 | −.12758 | 1.82511 | −1.88890 |
| Joint rotated | −1.75760 | .02307 | 2.12721 | −2.11567 |

True joint improves the mean weakest actual conditional margin
and lowers offset versus controls on these same twelve fresh
pair/seed exposures, **but mean contrast turns negative**. Across
48 fresh conditional pairs 0/48 opposite actual EOS signs,
0/48 both positive full-vocabulary target margins, 0/48 canonical
both-positive. The reduction of deficits is not transfer of
correct context decisions. Future balance must not sacrifice the
contrast or treat a locally feasible mixed partner update as
frozen-state or free-trajectory success.

| Protected arm | Old trained individual exact+EOS /24 | Old model-unseen /36 | New train first-form /36 | Fresh individual /24 |
|---|---:|---:|---:|---:|
| Base | 3 | 2 | 2 | 0 |
| Prior combined midpoint | 3 | 2 | 3 | 1 |
| Joint | 3 | 1 | 4 | 1 |
| Joint rotated | 4 | 2 | 2 | 0 |

Fresh individual successes: only xiii-fresh-3-stop in seed17
for joint and prior midpoint, literal `sensory signals`.
No correct longer completion, 2/48 fresh free pairs reach both
eventful opportunities (one each joint/midpoint), and 0/48 both
opposite free signs or exact+EOS. No deployment choice.

### C. Old retention and actual event availability

Common prospective old baseline under the same ordered inference
policy: 3/24 previously trained exact individual, 3/36 model-unseen
old exact, 0 paired correct in both and 0/36 new train probes.
Model-unseen old positive baseline all originates in seed17
(unchanged recipe; no positive baseline in seeds31/53). All
four arms preserve 3/3 originally correct old trained free cases.
Joint retains only 1/3 initially correct old model-unseen and
loses 2; protected, prior midpoint and null each retain 2/3 and
lose 1. No model-unseen gains. For prior trained and unseen old
conditional positions joint loses four previously eventful
positions each (66/72 and 101/108 jointly eventful, respectively),
other three arms lose none on these old positions (70/72 and
105/108 joint coverage). Actual joint old trained target-margin
lost/gained 0/4, mean joint margin change .00378; unseen 7/6,
mean −.00853. Rotated unseen 5/5, mean +.02911. Frozen old-projector
protection does not protect the evolving native event trajectory.
No retention admission or evidence that joint is safer than controls.

## Next decision — solve pressure across physical time, not one-step gain

The local two-row cooperative solver produces a reproducible signed
improvement and explicit evidence of what the auxiliary budget can
and cannot buy. An optimistic full-step witness rules out 109/120
actual mixed fork opportunities even if no base budget were reserved.
Purely reallocating a single step or raising a coefficient is therefore
unlikely to solve those cases under the stated geometry. A next
scientific experiment should separate **treatment per-event budget**
from **cumulative paired consolidation**: preserve and accumulate
verified supervised directional deficits over multiple actual
physical visits, use a protected, bounded cumulative joint constraint
objective rather than composing unverified frozen patches, and compare
against equally exposed ordinary/replayed and rotated controls.
Track both actual native weaker margins and correct separation across
each chronological visit, explicit remaining debt and retention on
positive old-model-unseen cases. Independently validate fresh free
outputs before considering any real G3 or main integration change.
