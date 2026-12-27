# CAM Phase XV — chronological protected displacement envelope and observed geometry

**Experimental small synthetic native CPU study only.** No G3 admission,
external decoder installation, production activation or main change. Phase XIV
showed that the real final displacement ball nearly saturates during the first
repeat; later actual visits often see negligible projector updates, despite
remaining canonical pair deficits. Positive simultaneous frozen witnesses also
showed that repeated visits alone cannot guarantee satisfying all TRAIN rows
in the fixed representation and old-coordinate protection.

## A. A nested budget, not an additive credit bank

Let W0 be the exact wave-origin native projector and Q the previously
declared frozen old TRAIN feature span, P=I−QQ^T. Let N be the full number of
declared legal supervised target positions (including EOS), and k the
one-indexed chronological position of an **actual, eventful, updated** receipt
in that immutable manifest. Define

```
r_k = R k/N,   R = 2.
||W_k - W0||_F <= r_k
||Q^T (W_k - W0)||_F <= 1e-5
||W_k - W_(k-1)||_F <= ||D_native,k||_F
```

The first 68 of N=136 positions are bounded by radius 1; the second half
gradually opens the remaining radial capacity up to the exact same final ball
as flat controls. There is *no* additive path-length budget: a sequence of
directions can move within or around the ball. A position without an actual
native credit receipt cannot update, regardless of ordinal. Missing events
are not silently replayed, and do not get fake ticks; the later actual
receipt uses its own declared ordinal.

As in previous phases, the native base proposal is
D_base=eta(P x)e^T with the actual local supervised CE/contrast error and
actual read. The Phase XIII auxiliary request is solved on the fixed
opposite calibrated TRAIN coordinate relative to the hypothetical
unrounded D_base, not a separately installed correction. The sum
D_requested=D_base+D_aux is clipped along its direction. If B=W_before−W0,
a=||D_requested||_F², b=<B,D_requested>_F and c=||B||_F²−r_k²,
then the positive root of a α²+2b α+c≤0 is
(−b+sqrt(b²−ac))/a for a>0. The final scalar respects the native step cap;
after source-dtype rounding, backtrack until the actual step, nested
displacement and old-coordinate drift are within their exact bounds.
No new interference is applied to the native forward, inference, readout
coordinates, cortical credit or physical event generation.

A default-flat policy retains prior behavior. The optional linear schedule
requires the complete exact legal supervised manifest, unique chronological
receipt slots, bounded cardinality, exact scoped owner, source/anchor,
native forward and training wave. A policy outside the guarded disposable
scope cannot update the projector. All pacing telemetry reports the ordinal,
allowed radius, prior/final actual displacement and unopened radial capacity.

## B. Representation localization: shared frozen geometry after training

The Phase XIV all-pair witness held the initial TRAIN coordinates fixed.
Here collect post-training actual, read-only canonical TRAIN STOP and GO
features from each arm's own exact restored native anchor. These are not
same-state counterfactuals across the arms; they are prospective/read-only
diagnostics of the resulting state. No fresh feature is captured for
this certificate; no diagonal matching, calibration refit or new weight
installation follows the observation. Missing eventful rows are omitted
and counted, never filled with zero or reconstructed.

Construct the inequalities on the observed coordinate v_i for target
and declared paired foil, relative to the **same old wave origin W0**
in every arm. G_i has v_i in the target column, −v_i in the foil column,
and zeros elsewhere. b_i=.05−v_i^T(W0_target−W0_foil). For a nonnegative
simplex vector lambda, G=Σ lambda_i G_i. Necessary conditions are

```
lambda·b <= 2 ||G||_F                           (unprotected)
lambda·b <= 2 ||P G||_F + 1e-5 ||Q^T G||_F    (protected)
```

The minimum of valid support bounds is also valid. A positive guarded
gap on even a subset of observed rows excludes simultaneous feasibility
of all the declared frozen rows at the radius. A failed search is
inconclusive, not feasibility. The unprotected envelope is a diagnostic
relaxation; it is not an intervention that discards protection.
A positive only-protected witness does not by itself establish
feasibility without protection. Compare both witness outcomes,
feature drift and event coverage, since coordinates and the available
subset change. No full-vocabulary competitor claim and no guarantee
for a changing future feature geometry.

The receipt-only audit independently reconstructs aggregate G from stored
actual TRAIN reads and declared signed target/foil column identities,
and recomputes supports and gaps using recorded origin margins. The
origin margin is measured from the exact old W0 during the execution; the
audit does not independently reconstruct W0 from a checkpoint.
The same audit checks pacing using chronological full native
credit receipts, including skipped positions and actual physical tick IDs.

## C. Matched study

Same exact old anchor, training-only calibration and protected basis
as Phase XI–XIV, same ordered preparation/decoder route and two real
counterbalanced repeats of 12 new training forks (136 legal target
positions). Existing native pilot determines actual preparation and frame
clocks. Four arms:
- joint_flat: fixed prospective TRAIN partner, flat radius 2;
- protected_paced: projected base, linear radius;
- joint_paced: identical joint solver as flat, linear radius;
- joint_paced_rotated: same locally requested joint norm with rotated
  protected null, linear radius.

All arms share the same final permitted radius, actual native per-event
cap, and chronological physical frame schedule. The realized path length
and final displacement can differ. The comparison joint paced vs joint
flat isolates the envelope intervention on an evolving trajectory,
not identical hidden state at later visits. Paced null and protected
paced distinguish auxiliary direction from pacing on their corresponding
evolving trajectories. No pair-memory or previous-live-partner changes
in this experiment.

Four new marker/prefix/tail combinations not used by the earlier studies
or training, same fixed tiny vocabulary. Score native conditional raw
dot products, EOS/CONT and full-vocabulary margins, independent free
native response and old TRAIN / old model-unseen per-case retention.
No release based on a positive auxiliary or witness result alone.

```sh
python -m tools.probes.cam_native_phase15 --seeds 17 31 53 --out phase15.json
python -m tools.probes.cam_paced_budget_audit phase15.json --out pace-audit.json
python -m tools.probes.cam_joint_fullstep_audit phase15.json --out fullstep.json
python -m pytest -q tests/test_cam_paced_budget.py
```

## D. Default compatibility and local validation

Compared with exact Phase XIV checkout. Three no-scope default inference
seeds agree in 27/33 raw digests; 33/33 under the explicit projection
excluding latency and process-local cache pointers. The raw restored owner
and physical wake ticks agree. Default native training agrees across all
three seeds in initial state, whole cortex, SLL, RNG, clock, training metrics
and native free receipt. Full raw posttraining hashes differ across
processes; within-owner rollback is exact in each checkout. No experimental
pace scope is active in these comparisons.

[Raw parity receipts](cam_phase15_default_parity_2026-12-27.json).
Selected CPU contract plus all CAM tests: **3,207 passed, 8 skipped, 15
subtests passed**, 251 selected entries, 245.67 s. Thirteen new focused tests
cover the linear envelope, exact chronological manifest, absent/repeated
positions, invalid inputs, rounded cap and protection, simultaneous support
recheck and eventless abstention. Separate NightLab/native-generation seam:
**1,007 passed** (77.67 s, not additive as unique tests). Compilation and
whitespace checks pass.

## E. Three-seed result

Source `09c17e4e1cfb66d83352928808ea52b4edaf492468e2b80c44eacf1c274a8250`.
Seeds 17/31/53. The exact matched clock is 434/442/416 training ticks
per seed/arm, 136 declared targets (5,168 training ticks across 12 arms;
1,383 actual projector update receipts). Baseline and trained frontiers:
**576 actual free rollouts, 1,980 native dot-exact conditional
distributions, 1,889 eventful, 8,575 evaluation ticks**.
Maximum old subspace drift 4.831e−7. Every cap and matched clock verified.

### E1. Pacing prevents collapse of the second repeat

| Arm | First repeat path norm sum | Second repeat path norm sum | Steps ≤1e−6 first | Steps ≤1e−6 second |
| --- | ---: | ---: | ---: | ---: |
| Joint flat | 32.33335 | 4.03799 | 23/167 | 136/181 |
| Protected paced | 19.65185 | 28.79175 | 0/169 | 0/178 |
| Joint paced | 18.32587 | 27.25005 | 0/167 | 0/177 |
| Joint paced rotated | 17.44192 | 26.12791 | 0/162 | 0/182 |

All 1,035 actual paced update receipts independently rechecked;
zero tiny steps at the stated threshold compared with 159/348
flat. True joint second-repeat path is 6.75× flat, at the same permitted
per-event and total displacement cap. This is path length, NOT a
6.75× bigger displacement or faster learning. First-repeat endpoint
true joint radii .9999992/.9999998/.9852937 instead of
1.999999999/1.999999997/1.9969237; final
1.99999982/1.99296553/1.99561269 vs flat ≈2.
The true paced trajectory distributes actual movement across the second
physical repeat; its expanded path is not by itself a quality gain.

| Arm | Actual mixed joint events | Full feasible requests | Both mixed margins ≥.05 after / before | Mean weak gain |
| --- | ---: | ---: | ---: | ---: |
| Joint flat | 129 | 12 | 4 / 1 | .120985 |
| Joint paced | 124 | 12 | 3 / 1 | .126316 |
| Joint paced rotated | 125 | 9 | 2 / 1 | .056419 |

On 116 common actual slots true paced vs flat, actual weaker mixed
margin gain .120442 vs .126928. On 116 common true paced vs rotated,
.125422 vs .057539. Each arm has own evolving mixed-time geometry.
Thus pacing does not establish a stronger individual joint credit
gain than flat, despite making many more late steps nontrivial.
The optimistic full-native-step necessary bound certifies 338/378
insufficient (flat 116/129, paced true 109/124, rotated 113/125).
This ideal exact-protection bound ignores the nested/final ball and
positive allowed Q drift; same limitations as XIII.

### E2. Observed representation changed, but remains constrained

All 24 prospective TRAIN rows per seed: protected witness raw gaps
1.412492/1.621208/2.450021. All three optimistic unprotected witnesses
are inconclusive at radius 2, negative search gaps. After training,
protected witnesses remain positive in **12/12 arm/seed frontiers**,
even on the captured subset. All 12 unprotected searches remain
inconclusive. Each witness/guard independently recomputed from receipts.

| Arm | Seed 17 gap (rows) | Seed 31 gap (rows) | Seed 53 gap (rows) |
| --- | ---: | ---: | ---: |
| Joint flat | .194792 (24) | .132829 (24) | 1.050727 (24) |
| Protected paced | .444656 (24) | .504466 (24) | .674427 (20) |
| Joint paced | .123791 (24) | .087914 (24) | .738622 (23) |
| Joint paced rotated | .267947 (20) | .201210 (24) | .872711 (24) |

True paced reduces the *found* positive protected gaps relative to
flat at every seed, including both full-coverage cases 17/31.
These are conditional witness lower bounds, not solved optimal residuals.
The 53 coverage differs; lower gaps on fewer rows cannot establish
a better complete geometry. This is evidence for prioritizing
representation/protection interaction, not for lifting protection:
unprotected searches are inconclusive, and feature displacement itself
does not establish useful context or language. The actual forward
coordinates evolved, and the same old origin/total radius remains
insufficient for these observed frozen constraints.

### E3. Native outcomes and retention

| Arm | Fresh both-eventful conditional / 12 | Mean weaker canonical margin (eventful) | Individual free exact+EOS / 24 | Free pair both correct / 12 |
| --- | ---: | ---: | ---: | ---: |
| Joint flat | 12 | −1.789525 | 1 | 0 |
| Protected paced | 11 | −2.192711 | 1 | 0 |
| Joint paced | 12 | −1.991680 | 0 | 0 |
| Joint paced rotated | 11 | −2.297161 | 0 | 0 |

46/48 jointly eventful fresh conditional pairs, **0/48 correct paired
EOS signs/full-vocabulary and 0/48 actual free both correct**;
only 1/48 free both eventful. Both individual fresh successes are
`sensory signals` STOP cases. Fresh weaker margin true paced worse
than flat, with equal event coverage. Pacing is not accepted for language.

All four arms retain the 3/3 old TRAIN initially correct free cases.
Old model-unseen three baseline positives: flat retains 1/3 (two
new gains); all paced arms retain 2/3 (no new gains). Count loss/
gain separately. Crucially, previously eventful conditional position
losses on old TRAIN / old model-unseen:
- flat 11/13;
- protected paced 3/5;
- true paced 3/1;
- rotated paced 2/2.

True paced loses fewer old model-unseen events than flat, and gains
7 previously nonpositive old TRAIN and 7 old unseen conditional margins.
The novel free task still fails; no generalized retention claim.
Old model-unseen success baseline is concentrated in one seed.
The physical event effect is encouraging but not an isolated
causal mechanism, as training states diverge.

**Decision:** accept the chronological envelope as a tested experimental
budget mechanism only; do not activate it in default operation.
The next stage must address the *representation/protection interaction*
using receipt-local multiscale eligibility/dendritic or context
plasticity, fixed total budgets and matched controls. Preserve old
free performance and event coverage; do not merely relax protection.
The smaller but still positive shared protected gaps give a measurable
target. A separate unconstrained or pure geometric diagnostic can
localize the blocked subspace without altering native inference.

[Raw native synthetic evidence](cam_phase15_paced_budget_2026-12-27.json.gz),
decompressed SHA256 `a8f3b5a11357692f3915073241c7c55f172ee47bc24b23490c23d006aef3ae26`.
[Receipt audit](cam_phase15_paced_budget_audit_2026-12-27.json),
[optimistic full-step bounds](cam_phase15_fullstep_bounds_2026-12-27.json).
