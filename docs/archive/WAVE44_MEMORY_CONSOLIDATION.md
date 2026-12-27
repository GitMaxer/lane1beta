# Wave44 — Memory Consolidation (Flat / Lane1)

Research branch, 2026-12-27. No release, no master checkpoint access.

## Mechanism: qualified event-balanced NREM

The existing cortical tagged replay queue is populated by awake
`IntegratedOrganism.record_credit`. Each scored token may carry a native
`learning_receipt` with its whole-event ID, pair ID, window offset, absolute
event position, target, prefix, and loss. Distinct windows of one event do
not represent distinct memories. SCCO I-15 already previews and transfers
real tagged fast synaptic weight to slow weight under mutable-mask and
clamping protections. Wave44 changes the order, **not** the weight rule.

Opt in with `IntegrationConfig(replay_qualification_enabled=True,
replay_balanced_enabled=True, replay_audit_enabled=True)`. The audit is
recommended, qualification required. Defaults (including legacy serialized
config without the new attribute) retain existing behavior.

- Validate scored event address; leave legacy/malformed receipts queued,
  with explicit counts, instead of guessing independent events.
- Order by fewest successful captures in the current NREM bout, descending
  existing priority, then original FIFO. Two positive captures per event
  per NREM bout is a conservative experimental cap, not a measured optimum.
- Scan the resulting order with the existing per-column readiness profile;
  only predicted positive capture proceeds through the physical tick.
- Count only *actual* positive slow transfer against the quota. If the
  preview becomes zero during the physical tick, reinsert the exact record
  at its original position. A repeatedly invalidated preview can still
  postpone other candidates; this bounded experiment does not guarantee
  eventual service.
- Reset the quota only on actual NREM entry (including explicit sleep
  requests); repeated requests within the same NREM do not reset it.
  State is owned by the runtime and participates in snapshot/rollback.
- Normal metabolic, learning and replay-interval gates remain in force.
  No pruning, label-based input, added weight update or cortical bypass.

Files: `ziwago/scco/replay_balance.py` (identity/order),
`replay_qualification.py` (shared readiness), `ziwago/organism/integrated.py`
(native policy and receipts). Sleep report `cortical_replay_qualification` adds
eligible, invalid/legacy and quota-deferred **record-scan** counts;
`cortical_replay_balance` records positive captures, requeues, per-event
counts. `cortical_tagged_replay_audit` checks transfer, tag consumption,
off-cue changes and immediate fast+slow conservation. Cue match/locator
is not evidence that a specific episode owns the affected shared tags.

## Matched native retention experiment

`tools/probes/memory_consolidation.py::run_experiment` requires a paused
disposable Flat, exact `save_trace_anchor` receipt and independently pinned
retention panel hash. An operator must establish that the panel is older
knowledge, separate from the current training/replay exposures. Digest checks
identity, **not** semantic disjointness. Never use reserve results to tune.

1. In separate read-only evaluation contexts, freely generate each panel
   response from the baseline without n-grams, active inference, teaching
   or adaptation release. Require exact native surface IDs from allowed
   responses and committed decoder EOS. Report full raw answers/IDs,
   actual physical ticks, finish reason; eventless/non-decoder is unavailable.
2. Execute three branches from the same exact anchor and RNG:
   `no_replay` suppresses the cortical tagged selector via timestamp for
   this experiment (not a global hippocampal/physiological ablation);
   `qualified_priority` uses existing highest-ready-priority;
   `balanced` uses Wave44. All request native sleep and take the same
   bounded number of native physical ticks; no forced wake or pool resets.
3. Measure the same protected panel from each resulting state independently,
   only if naturally awake. NREM/REM at the budget boundary means
   INCONCLUSIVE_NO_NATURAL_WAKE, not failed knowledge or successful retention.
   Report phases, queue sizes, actual L1, located positive captures,
   diversity, locator overflow, audit and native recall. No-replay
   control must actually have zero cortical tagged attempts.
4. A single observed lost baseline-correct case blocks a favorable balanced
   retention result. Require at least two previously correct families by
   default, no missing observations of known cases in any arm, no control
   regression, positive balanced transfer, clean local transfer audit and
   matched natural awakening. The result is descriptive on the pinned
   panel, not generalization, statistical superiority, or consent to deploy.
   Qualified priority's losses are separately visible. No aggregate gain
   can compensate for the loss of an individual known case.
5. Refuse execution inside read-only evaluation or with nontransactional
   external sleep, grounding or think callbacks (their side effects cannot
   be rolled back). Every branch exits via the full checkpoint before-image rollback.
   Verify exact anchor after each branch and on exceptional exit. No
   candidate is retained, no weights are installed, `release_permitted=False`.

Defaults: 128 sleep ticks per arm (max 4096), up to 8 cases (max 32),
16 decode token decisions (max 64), 64 prompt tokens (max 256), cooperative
300-second budget. The default 128-tick budget is a diagnostic smoke
trajectory, NOT a complete sleep cycle: stock physiology has minimum NREM
2000 ms and REM 1000 ms, and actual recovery can take longer. For a retention
experiment on a disposable recipient, explicitly select a sufficient bounded
trajectory (e.g. 4096 ticks) and suitable cooperative deadline; no guarantee
of wake. Use the existing
limited runner on the Windows host for real experiments; use a fresh anchor
from the current source, not a Wave43 anchor. The time limit is checked
between native ticks and generation calls, not an external hard deadline.
Do not run on the master or concurrently with other writers.

## Verification and limitations

Local: 9 deterministic Wave44 controls, 32 total Wave41–44 controls;
Python compileall for changed source/tests passed. No local PyTorch, no
full checkout. Four targeted native CPU tests registered in CI: actual
synapse preview, opt-in config, reduced organism NREM capture and tiny
exact-anchor rollback (fixture includes artificial tagged fast weights
where stated; not a trained memory result). First CPU CI #206: 2901 passed, 2 failed, 8 skipped, 43 subtests.
One failure identified a native variable shadowing bug between per-event
counts and cortical spike counts; fixed the local name. The following
Monte Carlo Fisher failure may have been caused by Wave44 fixture RNG
leakage; isolate global RNG/thread state in the new native tests and rerun
without relaxing the Fisher assertion. Corrected-source CI pending.

No full-size checkpoint, GPU, actual learned-memory retention, G3, reserve
or promotion result yet. The code only enables their controlled evaluation.
