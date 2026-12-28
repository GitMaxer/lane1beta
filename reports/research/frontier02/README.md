# Frontier 02 — anchored dynamic synaptic trust region

**Status: detached numerical instrument, not qualified native learning.**
Base: `66bd740a94804974921c4d4e96e6f6cfeeb805ce` (main).
This change is independent of [Frontier 01 PR #46](https://github.com/GitMaxer/lane1beta/pull/46).
No files under `ziwago/`, source qualification records, checkpoints, data, or
inference entrypoints change. No new runtime dependency is introduced.

## Motivation and scope

[Issue #44](https://github.com/GitMaxer/lane1beta/issues/44) reports that
protecting the Mesh projector's scores on an old training span did not
guarantee retention when the actual native read moved out of that span.
The crossed W/read and source-block observations point to changing
dendritic context, not only W drift. Freezing dendritic learning protected
old skills but prevented new ones. These are historical observations, not
results of Frontier 02.

The contemporaneous [ca3-fix selective-memory preregistration](https://github.com/GitMaxer/lane1beta/blob/411e1cab2fe5b3dd0fac97755fb268ce07e07993/tools/probes/ca3_fix/results/hour-selective-memory/preregistration.md)
tests a fixed prior dendritic writer feature SVD, a separate TDR support
intervention and bank variants. We deliberately do **not** duplicate those
arms or change TDR ranking at inference. The question here is whether the
allowed local write itself can follow the **current** nonlinear old-context
geometry while demonstrably improving the genuine new local training credit.

## Algorithm

`tools/probes/frontier_dynamic_trust_region.py` is a bounded, NumPy-only
decision instrument. A caller supplies the *realized* stock proposal d in
authorized local Euclidean coordinates, an immutable old TRAIN anchor a
captured before B, per-row absolute tolerances t, and a detached
`probe(delta)`. A probe must return the old TRAIN observations, new
eventful TRAIN local loss and rollback receipts from the same origin.
The supplied identifiers and restore flags are validation contracts,
**not authenticated physical proofs**; a native adapter must establish them.

Let F be the current old-context read function under a trial write, and
L the current new-event local loss. Define r = (F(0)-a)/t. With a fixed
central difference step h, compute the local Jacobian J of normalized
F at the **current** owner, not the pre-B owner. First try:

```text
minimize    ||u - d||² / 2
subject to  -b <= r + J u <= b   (one constraint per identified row)
            ||u||₂ <= radius
b = 1 - reserve
```

Dykstra projection solves the intersection of slabs and an L2 ball,
including dependent rows and zero sensitivity. If the inward reserve is
infeasible or does not converge within budget, solve once with relaxed
working bounds b_i = max(1-reserve, |r_i|). The **hard budget remains 1**.
If even this fails, abstain.

Admission is separate from the linear solve: use at most eight geometric
backtracking trials by default, with directions aligned to the real
proposal, and require every actual nonlinear old row within tolerance,
strict positive new credit gain, bounded step norm, matched identity,
event availability and restore flag. A repeated zero probe must return
the same old values and new loss before accepting any write. Change the
radius for the subsequent event: grow by at most 25% after a first-trial
low-linearization-error success, otherwise halve within the fixed limits.
No anchor rebasing, silent success, or automatic fallback to the unguarded
stock update. Decisions contain status, counts, candidate trial metrics
and receipt IDs; the caller owns actual write/rollback.

Why the inward attempt matters: staying exactly tangent to a curved
constraint at its hard boundary can fail for every positive finite step.
Restoring interior slack enables continued progress along a curved
feasible manifold. The no-recenter arm retains the initial failure mode.

Hard implementation bounds: 32 coordinates, 512 anchored scalar rows,
256 sweeps per projection, at most two projections, at most 12 candidate
trials. Probe calls <= 2*dim + max_trials + 2. Memory is O(rows*dim);
compute is O(sweeps*rows*dim) plus detached readback cost. No unbounded
history or full-weight Jacobian. Corrections can change sign within the
authorized local space; a verified orthonormal mapping and eligibility
envelope are required before translating coefficients into synapses.
This is engineering, not proof of biologically local learning.

## Synthetic test and complete negative controls

Reproduce from repository root:

```sh
python -m unittest discover -s tests -p test_frontier_dynamic_trust_region.py -v
python -m tools.probes.frontier_trust_region_experiment --summary
# omit --summary for all per-step traces
python -m compileall -q tools/probes/frontier_dynamic_trust_region.py tools/probes/frontier_trust_region_experiment.py tests/test_frontier_dynamic_trust_region.py
```

Five fixed algebraic seeds (7,17,29,41,71), 48 B steps per arm, six
coordinates, three old scalar constraints, t=0.025 per row, maximum
write radius 0.12. The nonlinear functions deliberately create a rotating
old tangent subspace and spare compatible degrees of freedom. New loss is
a quadratic in three coordinates. These are not neural recordings,
language cases, or actual TDR. Initial mean new loss is 1.73594967.

| Arm | Mean final new loss | Worst peak old drift / tolerance | Seeds within budget | Guard readbacks |
|---|---:|---:|---:|---:|
| Stock | 1.47e-17 | 27.5696 | 0/5 | 0 |
| Scalar shrink + actual old guard | 1.152402 | 0.997499 | 5/5 | 1776 |
| Fixed initial tangent + actual old guard | 1.152402 | 0.997499 | 5/5 | 1776 |
| Dynamic, no reserve recovery (initial prototype) | 0.952283 | 1.000000 | 5/5 | 4725 |
| Dynamic, inward reserve recovery | 0.000017504 | 0.994315 | 5/5 | 3603 |

All values and per-seed endpoints/status counts: [results.json](results.json).
Guard readback counts exclude post-step audit measurements common to all
arms; scalar/static count candidate checks, dynamic additionally counts
baseline, sensitivity, and repeated-zero checks. They are **not a
compute-matched comparison**. Static equals scalar in this deliberately
chosen geometry because the new direction already belonged to the
initial tangent. The improvement is a mechanism counterexample, not
a superiority assertion on general tasks. Inward recovery was introduced
after observing boundary stalls on these same synthetic seeds; no
independent synthetic efficacy confirmation is claimed.

**Negative results / limits:**

* There is one extra old relation excluded from the anchor and never
  passed to the optimizer; its mean final absolute drift is **0.97029**
  for the dynamic arm vs 0.37393 for scalar/static. The preserved rows
  are therefore **not evidence of generalization to held-out memory**.
  The example intentionally demonstrates this limitation.
* In the incompatible one-dimensional control the dynamic guard takes
  one small write then abstains 47/48 steps, with max old drift 0.0225
  and final loss 0.477753 (initial 0.5). No spare compatible direction
  exists, and the algorithm does not fabricate learning.
* First prototype without inward recovery repeatedly hit the curved
  boundary (documented independently by its ablation). Even the improved
  gate costs 3603 readbacks over 240 writes, ~15 per step.
* 22 CPU unit/contract tests pass locally (Python 3.12, NumPy 2.3.5).
  The full native runtime, physical read/restore, eventful language
  acquisition and sleep/consolidation are **not tested** in this change.
  No master checkpoint or native assets are needed for these tests.

## Proposed native qualification, before any production change

This is a plan, **not an executed native experiment**. Obtain the exact
qualified source and allowed assets, use the repository resource limits.
Require a real qualified A owner and parity of repeated native raw
generation, or report abstention without running treatment B. Use fixed
seeds 1883 and 1885, identical mode and curriculum/order within all arms
(explicitly record native vs consistent_balanced); keep reverse/new panel
1891 reserved until protocol fixed. Never select mode using B outputs.

1. **Stock receipt and footprint.** Observe actual writer
   `DendriticPlateauMatrixReadout._learn_readout_token` (basal/core,
   regulator and bank side effects) and Mesh
   `SpikingLanguageLoop.learn` / `_update_projector` separately.
   Bind actual event frames, prefix, role CONTINUE or STOP, source hash,
   touched indices, pre/post deltas, cache invalidation and chemistry
   chronology. A no-op or eventless native write cannot create a new
   credit. Start with one writer at a time; don't jointly patch them.
   Establish a 2–8 dimensional orthonormal basis *inside* the eligible
   write support that represents the realized stock delta with verified
   residual; no corrective entries outside that support. Abstain on
   footprint/receipt mismatch, bank/trace aliasing, or nonrepresentable
   proposals. Keep the existing source qualification unchanged.
2. **Train-only reference.** At qualified pre-B A owner capture full
   eventful, native A TRAIN role receipts, including old dendritic and
   actual TDR context (`Flat._language_tdr_context_scores`), final
   grounded Mesh read and full-vocabulary target-vs-competitor margin;
   record both content and EOS independently. Predeclare stable row
   identities, block/coordinate selection, scaling and tolerance units.
   Use bounded component summaries plus complete out-of-budget native
   block checks (do not let a sketch hide drift). Never feed heldout
   cases, future answers or evaluation selected ranks to the guard.
   Old values are only compared in detached TRAIN write admission;
   no replay of old read vectors as native inference inputs, no masks.
3. **Trial transaction.** On isolated copies of the same pre-write owner
   apply each proposed sparse local delta then run the native train-panel
   readbacks afresh, with real dynamics and actual vocabulary, and
   compute new local loss from its genuine event/credit identity.
   Fingerprint RNG, owner state, clock, vocabulary, optimizer/regulators,
   CA3 bank, traces, and caches, not just W. Require exact pre/post
   restoration for *every* trial and zero-control; reject unaccounted
   side effects and any eventless old or new required read. A NumPy
   trial alone cannot satisfy this contract. Verify the actual applied
   delta/readbacks and exact transport before any accepted real write.
4. **Matched arm comparison.** Predeclare stock, scalar shrink,
   historical fixed projection, dynamic without recenter and full
   dynamic arms under the same writer scope and B120/240/360 schedule;
   compare both equal physical B learning ticks and resource-matched
   trials. Record all role receipts, trial counts, abstentions, write
   norm/footprint, old score/vote/read drift, real runtime, RAM and
   endpoint free outputs. Include sham/no-write and full rollback
   controls. Start with small replay pilots; full physical panels
   per finite difference may be prohibitively expensive. Only pursue
   compressed support or analytic local sensitivities after measured
   parity; exact nonlinear readback remains the admission gate.
5. **Native gate.** In isolated free evaluation (no teacher prefix or
   altered inference route, full vocabulary), require A8/8, B>=6/8,
   >=3/4 heldout in each family, >=2 per B color, all 16 first events
   available, actual content+learned EOS, exact same-owner pre-B repeat
   and terminal restore. If A acquisition gate fails, no B tuning;
   if transfer fails, log raw answers and denominators rather than
   reporting surrogate success. Replicate on independent crossed
   family/order before any promotion, then perform source-specific
   qualification of any future `ziwago/` change.

Frontier 01's complete owner/transport and whole-route TDR intervention
seams are complementary evidence, not a dependency of this PR. No
production deployment, inference substitution, gate weakening or
master-checkpoint access is proposed here.
