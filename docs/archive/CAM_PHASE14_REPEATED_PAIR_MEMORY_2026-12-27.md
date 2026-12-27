# CAM Phase XIV — repeated physical paired credit and residual memory

**Experimental native synthetic diagnostic only.** No G3 admission,
external decoder, release, production activation or main change. Phase XIII
found an optimistic full-native-step budget insufficient in 109/120
recorded opportunities. Here we permit two real physical visits per declared
training pair without increasing the final projector displacement ball or
native per-event cap. We do not extrapolate a frozen pair correction across
a moving native state.

## A. Causal pair memory

All modes retain Phase XIII's two-row solver with A0=(x_s^T,−x_g^T),
A=A0(I−QQ^T), and residual b=m·1−A0 w_base, m=.05. The previous opposite
coordinate is either the prospective **actual TRAIN-only** calibration or
the most recent actual, eventful, supervised opposite fork read in this
same wave. It is never a same-state counterfactual. No held-out or
old model-unseen coordinates enter the update. The cache is detached,
CPU, scope-local, and keyed by the exact ordered prompt-ID pair, not
family labels or a global token cache. Every occurrence has a separate
native pair index/position, and the declared bounded repetition count
must match every calibrated pair exactly.

For a real receipt at tick t, let d_t=max_i max(0,m−A0_i w_after) be the
remaining mixed canonical deficit measured **after** source-dtype rounding
and clipping. The scalar state and auxiliary share are

```
D_next = 0.5 D_prev + 0.5 min(1,d_t)
s_t = 0.5 + 0.4 D_prev
R_t = sqrt(2) s_t ||D_native,t||_F
```

D starts at zero for each exact pair. It is bounded in [0,1] and never
stored in native weights or used at inference. The solver produces a
rank-two auxiliary request bounded by its radius; the combined native
base and auxiliary still pass the original measured source-rounded
per-step cap, final ||W−W_origin||_F≤2 and ||Q^T(W−W_origin)||_F≤1e−5.
There is no extra update at an eventless position, replay-created tick,
or accumulated historical gradient. A prior live partner may be stale:
report its actual physical tick and age; report pre/post residuals
on the declared mixed-time geometry. A separate receipt audit validates
the latest actual opposite side, causal clock, exact updated native
credit row, scalar recurrence and requested radius. The cached feature
digest is FP64 and the native live feature digest may use source dtype;
the audit does not claim a cross-dtype hash identity.

## B. One simultaneous frozen TRAIN feasibility certificate

Phase XIII's independent single-pair radius bounds allow a different
final delta for each pair. The Phase XIV diagnostic includes all actually
captured canonical STOP-vs-CONT rows, with one shared full registered
projector delta, preserving the old TRAIN span. Represent each row
constraint as <G_i, Delta> >= b_i. For any lambda on the nonnegative
simplex, set G=sum_i lambda_i G_i and P=I−QQ^T. Every admissible delta
must obey

```
lambda·b <= 2 ||P G||_F + 1e-5 ||Q^T G||_F.
```

A positive guarded violation, independently rechecked at the resulting
lambda, rules out all declared frozen pairwise rows simultaneously under
the declared bounds (not changed native features or relaxed protection).
It is an optimistic pair-foil problem; it does not require the other
vocabulary competitors and consequently cannot prove correct language
if inconclusive. The solver never installs a candidate.

## C. Matched study

Same exact old anchor, same old TRAIN protection and prospective
TRAIN-only calibration, same ordered route as XI–XIII. Two repeats of
the 12 new counterbalanced pairs, reversed ordering on the second
repeat with the existing curriculum. 136 declared target positions.
The native CE pilot specifies the actual matched physical frame and
preparation schedule; all four actual training arms reuse it:
projected base (protected), previous joint solver with frozen
calibration partner (joint), joint with prior live partner and scalar
residual memory (joint_memory), and its local equal-norm rotated null
(joint_memory_rotated). The null independently uses that arm's evolving
real observed partner and debt; exact cross-arm auxiliary norms are not
asserted. Memory vs joint contrasts a **bundle** of updated geometry and
adaptive auxiliary share, not the isolated effects of these additions.
No selected held-out outcome enters memory or parameter choice.

New four marker/prefix/tail combinations not used in preceding studies;
same tiny lexical vocabulary. Measure actual conditional raw dot
coordinates, independent free rollouts, old trained and old
model-unseen per-case retention separately. Phase XIII one-pass
results are historical exploratory comparisons, not matched exposure
controls.

Reproduce:
```sh
python -m tools.probes.cam_native_phase14 --seeds 17 31 53 --out phase14.json
python -m tools.probes.cam_pair_memory_audit phase14.json --out memory_audit.json
python -m tools.probes.cam_joint_fullstep_audit phase14.json --out fullstep.json
python -m pytest -q tests/test_cam_pair_memory.py
```

## D. Default parity and tests

Compared with exact Phase XIII checkout; three default inference seeds
match 27/33 raw digests and 33/33 under the documented projection
excluding latency and process-local cache pointers. The raw restored
owner and wake ticks agree. Default native training matches full cortex,
SLL, RNG, initial state, physical clock, spiking metrics and raw native
free receipt across all three seeds. Full posttraining raw digests differ
across processes, and within-owner exact full rollback succeeds in both
checkouts.

Selected CPU contracts plus CAM tests: **3,194 passed, 8 skipped, 15
subtests passed**, 250 selected entries (272.29 s). Thirteen new focused
tests passed, including repeated scope bounds, chronological cache,
opposite-only and per-pair isolation, detached copy, invalid residual/
replayed receipt rejection, bounded debt/share and simultaneous shared
frozen constraints witness. NightLab/native-generation seam: **1,007
passed** (89.63 s); not additive as unique tests.

## E. Three-seed result

Source `48146214fde55c72b9636539265128c6dfec4a4aa58096bc98d03be6063a787f`.
Seeds 17/31/53. All four arms have exactly matched 434/442/416 physical
training ticks per seed, 136 declared targets each (5,168 training
ticks across 12 arms, 1,381 actual updates). Baselines and trained
frontiers: **576 actual free rollouts, 1,980 native dot-exact
conditional distributions, 1,780 eventful, 8,563 evaluation physical
ticks**. Maximum observed old frozen subspace drift 4.018e−7. All
actual per-step and total final displacement guards passed.

All 24 observed frozen canonical rows per seed have **independently
rechecked positive simultaneous infeasibility witnesses** at radius 2
and old protection drift tolerance 1e−5. Guarded raw gaps 1.412492,
1.621208, 2.450021 for seeds 17/31/53 (numerical guards ≤1.51e−7).
Thus even with every frozen training pair sharing one final projector
delta and ignoring other vocabulary competitors, these frozen
constraints are not jointly satisfiable. This says nothing conclusive
about a solution with altered feature geometry.

| Training arm | Actual mixed joint events | Locally full feasible requests | Actual both margins ≥.05 after / before | Mean weak mixed margin improvement | Mean max residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint / frozen counterpart | 129 | 12 | 4 / 1 | .120985 | 1.486617 |
| Joint + memory | 123 | 22 | 5 / 2 | .126186 | 1.321860 |
| Memory rotated | 119 | 18 | 2 / 1 | .050940 | 1.526951 |

On 106 event slots shared by memory true and memory null, local
observed weaker mixed margin improvement .142158 vs .053747. On 119
slots shared by memory and repeated fixed-reference joint, .127793
vs .129469. These are local changes on each arm's own evolving mixed
geometry, not identical-state comparisons. No clear incremental
local advantage over repeated joint. The optimistic full-native-step
necessary audit certifies 322/371 insufficient (joint 116/129,
memory 100/123, memory null 106/119); ideal exact Q complement,
ignoring final wave ball; same qualifications as Phase XIII.

The causal memory audit verifies 82/123 previous actual opposite
reads (mean age 78.73 physical ticks) and 77/119 in the rotated arm.
Mean auxiliary share .65873 / .66980 true/null. Actual local debt
updates are chronological and residual-driven, not inferred hidden
events; 21/36 true and 16/36 null calibrated pairs had four eventful
fork visits. Mean memory true weak gain by successive actual
receipt visits: .214260, .216435, .003526, .005853 (n=36/35/31/21;
different coverage). The full final ball is nearly exhausted by
the end of the first physical repeat in all arms/seeds (radii
1.98026–2), same limit thereafter. True memory first vs second repeat
total actual step path 30.92687 vs 3.61336, tiny steps ≤1e−6:
27/165 vs 122/177. This path length is not displacement: already
accumulated changes may move around or into the ball. Budget saturation
and changing features both matter; only matched evidence supports
the observed plateau, not universal causation.

| Arm | Fresh conditional pairs jointly eventful / 12 | Mean weaker canonical margin (eventful only) | Fresh individual exact+EOS / 24 | Free pair both correct / 12 |
| --- | ---: | ---: | ---: | ---: |
| Protected | 12 | −2.153018 | 0 | 0 |
| Joint | 11 | −1.850324 | 2 | 0 |
| Joint + memory | 10 | −1.863262 | 2 | 0 |
| Memory rotated | 12 | −1.934842 | 2 | 0 |

45/48 fresh conditional pairs jointly eventful, **0/48 paired EOS signs
or full-vocabulary both correct; 0/48 free both correct**, only 4/48
free pairs both eventful. All six individual successes are the same
short `sensory signals` family in repeated seeds, including null.
Unequal event coverage limits conditional mean comparisons. Old TRAIN
three baseline successes retained by all arms; previous unseen baseline
three, retention protected 2/3, joint 1/3, memory 2/3, null 2/3. New
individual gains do not count as retaining previously correct cases.
Memory loses 18 old TRAIN and 27 old model-unseen previously eventful
conditional positions (versus 3 and 2 in null). Geometry protection is
not an eventfulness or retention guarantee.

**Decision:** receipt-driven credit memory is implemented and guarded,
but not accepted for language. Merely repeating or increasing radius
share inside the same wave cannot guarantee useful correction. Next
experiment: reserve and pace protected displacement across physical
visits, compare equal-total-budget matched controls, and localize the
representation bottleneck. A shared frozen certificate already strongly
suggests that projector-only adjustments under this protection and
geometry cannot satisfy all training constraints, even with unlimited
visits. Do not expand budgets or alter original receiver by default.

Raw synthetic native evidence [gzip JSON](cam_phase14_pair_memory_2026-12-27.json.gz),
decompressed SHA256 `1a8c5184ba1a355e0944ceb4af1d7ee8e9ff9a996b1d8484c2289cbd174acc4d`.
[Memory ledger](cam_phase14_pair_memory_audit_2026-12-27.json),
[optimistic full-step bounds](cam_phase14_fullstep_bounds_2026-12-27.json),
[parity](cam_phase14_default_parity_2026-12-27.json).
