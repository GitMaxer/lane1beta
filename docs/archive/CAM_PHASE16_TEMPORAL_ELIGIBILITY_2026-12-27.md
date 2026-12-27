# CAM Phase XVI — native protected fast/slow temporal encoder eligibility

**Experimental small synthetic native CPU study only.** No G3 admission,
production activation, external decoder installation or main change.
Phase XV made the second repeat's actual projector movement nontrivial, but
shared protected frozen infeasibility persisted in all twelve post-training
states. Here we change a genuine native representation owner, rather than
add more projector credit.

## A. The native representation seam

At the exact owned forward, let p_t be the actual per-physical-frame
Mesh population input (zero if the final zonal source gate did not fire).
The existing mesh-vector encoder M creates z_t=p_t M. Its adaptive
average pooled bins B are multiplied by the temporal encoder E. The
existing local transpose gives actual latent bin credit C; no target or
new signal enters the forward. The native temporal encoder request is
D0=eta B^T C / n_bins, eta=learning_rate*0.1*mod.
The native temporal-bin transpose gives c_t at the actual physical
ticks, including the same overlapping pooling intervals. The scoped
hook reconstructs z_t by the identical native vector-frame operation
and checks bitwise pooled equality with the owned native B. Exact
native logits, raw frame IDs, final source gate and fork receipt are
required. It is not a new unowned teacher or external backpropagation.

For each real frame with event gate m_t and physical tick delta d:

```
H_tau,t = exp(-d/tau) H_tau,t-1 + m_t z_t
A_tau,t = exp(-d/tau) A_tau,t-1 + m_t
e_tau,t = H_tau,t / A_tau,t if m_t=1, otherwise 0
```

Traces start at zero for **each** native owned dwell. Fast tau=1 and
slow tau=4 actual tick units. No previous target or previous token
history is replayed through another receipt; missing frames are not
fabricated, and eventless frame output is zero. This is a first
multiscale local eligibility mechanism on the native temporal
representation, not an installed new Genesis STP dynamics, full
fast/slow synaptic consolidation, BPTT, or learned global controller.
The fast-only correction uses e_fast−z. The dual correction uses
( e_fast+e_slow )/2−z. The true auxiliary is the old-protected
sum of outer products with the current actual local credit, including
eta/n_bins, capped at half ||D0||_F. The instantaneous native projected
proposal is retained. The control rotates this auxiliary in output
columns, removing its Frobenius component along the true auxiliary
and rescaling to the locally matched norm when available.
The null direction is not claimed to be neutral in every future
representation.

## B. Protection and budgets

Q_E is the orthonormal span of the actual old TRAIN native 256D vector
bins captured under the exact old anchor. It is not fit on old
model-unseen, new dev or fresh families. Old frozen feature-coordinate
mapping through E is protected; changing other native pathways can
still alter old inputs or events. The native mesh-vector encoder,
mesh synapses, router and cortex continue their normal local credit.
Their trajectories may differ as the encoder learns. Existing projector
joint paced treatment is shared by every arm.

The combined temporal matrix request is projected into Q_E's
complement. The actual source-rounded change must obey the same
native temporal-request Frobenius cap, chronological nested radius
2*k/N at the exact declared ordinal, old-coordinate drift ≤1e−5
and the existing [-2,2] parameter box. Instead of coordinatewise
clamping a protected direction (which could violate Q_E), intersect
the scalar step with the box, then backtrack until all actual rounded
constraints pass. A zero native gradient cannot accept an auxiliary
update. This budget is a separate temporal-encoder constraint;
it is not a statement that all other native synaptic displacement
or global computation is bounded by radius 2.

All policies are exact disposable training-only ContextVar scopes.
Without a scope the original native temporal update and clipping
execute unchanged. No new eligibility variable is persisted in runtime.
An independent receipt audit verifies chronological supervised rows,
actual physical frame ticks and final zonal winner mask, native
updated/error/logit identity, eligibility occurrence counts, all
rounded caps, matched-null norm/dot, old vector span coverage, prior
projector pacing, and the post-training frozen geometry witnesses.

## C. Matched study

Four actual arms: projected instantaneous (instant), fast-only
(fast), fast/slow mean (dual), and equal locally matched norm rotated
dual (rotated). All arm-specific traces are on their own actual
evolving native trajectory; cross-arm requested norms and native
states need not match. All have identical temporal protection,
budgets, fixed tau/strength, and Phase XV joint paced projector.
Both training repeats, 136 legal positions, same physical
preparation/frame clocks from the native pilot, three seed.
New fresh combinations, same tiny vocabulary. Actual eventful and
eventless counts, free generation, legal fork diagnostics,
old TRAIN and old model-unseen per-case retention separate.
The Phase XV simultaneous frozen geometry diagnostic is rerun on
actual new TRAIN coordinates with the same old origin/decoder basis;
the unprotected witness search remains an optimistic relaxation,
not a weight install.

```sh
python -m tools.probes.cam_native_phase16 --seeds 17 31 53 --out phase16.json
python -m tools.probes.cam_temporal_eligibility_audit phase16.json --out temporal-audit.json
python -m tools.probes.cam_joint_fullstep_audit phase16.json --out fullstep.json
python -m pytest -q tests/test_cam_temporal_eligibility.py
```

## D. Default compatibility and local validation

Compared with exact Phase XV checkout: no-scope default inference 27/33
raw digests, 33/33 under the explicit latency/process-pointer projection;
exact restored owner and wake ticks. Default training agrees in initial
state, whole cortex, SLL, RNG, clock, training metrics and native free
receipt in 3/3 seeds. Full posttraining raw digests differ across
processes; within-owner exact full restore succeeds in each checkout.
[Raw parity](cam_phase16_default_parity_2026-12-27.json).

Selected CPU contract + CAM: **3,221 passed, 8 skipped, 15 subtests
passed**, 252 selected entries (256.27 s). Fourteen new focused tests cover
causal physical decay, silent gates, bad provenance, single-event
abstention, matched null, old-span and actual rounded matrix caps,
box, zero native cap, invalid policy and no-scope inertness. Separate
NightLab/native-generation seam: **1,007 passed** (80.76 s; overlapping
suites, not additive unique count). Python compilation/diff check pass.

## E. Three-seed result

Source `01b9eb788b10a2d5fa13ba5ee65d2a7813bb9cc42236a4a94d8720b457aabe6b`.
Seeds 17/31/53. All four arms have exactly matched 434/442/416 training
ticks per seed, 136 legal targets each (5,168 training ticks across
12 arms, 1,386 actual update receipts). Baseline and trained frontiers:
**576 actual free rollouts, 1,980 native dot-exact conditional
distributions, 1,619 eventful, 8,367 evaluation ticks**. All projector
and temporal caps passed and independent audits rechecked all 1,386
temporal receipts. Old temporal vector span rank 48/43/48 of 256,
span residual ≤1.86e−14. Maximum temporal drift 1.369e−6 and
projector drift 5.141e−7. Verified actual physical source-mask equality
to final fresh winner counts in each frame.

| Arm | Actual temporal updates | Chosen auxiliary events | Eventful frames | Prior-event eligibility frames | Sum temporal applied step norms | Final temporal displacement range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Instant | 346 | 0 | 561 | 215 | .465044 | .01689–.01916 |
| Fast | 346 | 199 | 561 | 215 | .465849 | .01713–.01971 |
| Dual | 348 | 209 | 572 | 224 | .477075 | .01792–.02006 |
| Rotated | 346 | 199 | 561 | 215 | .470176 | .01703–.01949 |

Fast/slow traces differ on 209 actual dual receipt windows, compared
with 199 in the other arms. Sum chosen aux norms fast .037648,
dual .054747, rotated .051294. These are trajectory-dependent;
local rotated norm equality checked on every matched local request.
Temporal displacement is far smaller than the radius 2 upper cap;
do not infer radius saturation or a larger displacement as an
improvement. The original source-typed temporal native request is
itself small. No additional learned dynamics are inferred from trace
availability. The projector joint true improvement on 119 common
dual/instant slots is .122329 vs .125549, dual/rotated .122329 vs
.125549; this is each arm's own mixed geometry. The optimistic full
native projector step audit certifies 439/479 insufficient under the
same ideal protection/relaxed wave-ball conditions as XIII.

### E1. Shared observed frozen geometry

All 12 post-training protected witnesses remain positive on the
observed subset; all unprotected searches remain inconclusive.
Three original gaps 1.412492/1.621208/2.450021. Representative positive
post-training gaps (captured rows):

| Arm | Seed 17 | Seed 31 | Seed 53 |
| --- | ---: | ---: | ---: |
| Instant | .163161 (24) | .115499 (24) | 1.124735 (24) |
| Fast | .144894 (24) | .115548 (24) | .958593 (9) |
| Dual | .144985 (24) | .115548 (24) | 1.148010 (21) |
| Rotated | .163245 (24) | .115520 (24) | 1.124717 (24) |

The dual correction has slightly smaller found lower bound than instant
at full coverage seed 17, virtually unchanged seed 31; seed 53 is
different coverage. No generalized superiority or complete frozen
solution. The fast arm's smaller seed-53 lower bound covers only nine
rows, so cannot prove a better complete representation. The old
protections were not relaxed and no new decoder candidate installed.

### E2. Native free outcomes and retention

| Arm | Fresh both-eventful conditional / 12 | Mean weaker canonical margin (eventful) | Individual free exact+EOS / 24 | Free pair both correct / 12 |
| --- | ---: | ---: | ---: | ---: |
| Instant | 12 | −1.206988 | 2 | 0 |
| Fast | 10 | −1.005381 | 2 | 0 |
| Dual | 12 | −1.390927 | 3 | 0 |
| Rotated | 12 | −1.206994 | 2 | 0 |

46/48 jointly eventful fresh conditional pairs, **0/48 correct paired
EOS signs/full-vocabulary and 0/48 actual free both correct**;
8/48 free both eventful. All individual exact completions are the
short `basal` or `sensory signals` cases. The dual arm's extra
single completion is `sensory signals` at seed 53 and is not
paired generalization. Its average weaker fresh margin is worse
than instant or rotated at the same coverage. Fast has different
coverage; cannot compare its conditional mean unconditionally.

All arms retain 2/3 old TRAIN initially correct free cases, gain one
new correct case, and retain 2/3 old model-unseen initially correct
free cases without new gains. Thus no differential free-retention
improvement. Previously eventful old TRAIN / old model-unseen
conditional position losses: instant 18/26, fast 15/22, dual 11/15,
rotated 18/26. Dual reduces these losses relative to instant and
matched null, but remains imperfect. This suggests an effect on
native event delivery, not proof of broadly useful memory or
causality isolated from evolving training dynamics.

**Decision:** keep the experimental protected multiscale representation
seam and its physical receipts, without deployment. A small temporal
encoder correction does not alone overcome the common frozen pair
limits. Next: context/address retrieval (D1/D7/D8) and target-blind
transient CA3 control; later test deeper multiscale STP or slow
consolidation only with exact physical credit and explicit retention.
No increased projector budget is justified.

[Raw synthetic native evidence](cam_phase16_temporal_eligibility_2026-12-27.json.gz),
decompressed SHA256 `90c52f23577ef1cb77f0182d0c9ea5c8acb536c805677928e853478ef65e8093`.
[Receipt audit](cam_phase16_temporal_eligibility_audit_2026-12-27.json),
[optimistic full-step bounds](cam_phase16_fullstep_bounds_2026-12-27.json).
