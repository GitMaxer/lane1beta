# Ziwago SCCO I-19 — Unified Functional Credit

Research extension of I-18, opt-in and external to the default host. Unifies the
local FF-weight receipt (LSC), supervised pre-feedback prediction receipt
(REC-style outcome), and a fixed-decoder functional ablation review (FEC-style
criterion). This is not the final integration of AdaptiveMesh REC or SEM FEC.
No production code or previous files were modified.

## Protocol

1. `UnifiedCredit.begin(episode,tick)` opens `LocalCredit` observation.
2. Present input using the existing host, record logits with `predict(token,tick,logits)` **before** learning the target. Scores are copied; the returned action is the argmax. Caller is responsible for actually withholding labels before prediction.
3. Native `SpikingLanguageLoop.learn` receives the observed target. `confirm(token,tick,target,cues)` commits the local receipt and records observed classification reward (+1 correct, -1 incorrect) and pre-update NLL. Native learning rules remain unchanged. The reward is metadata, not an additional DA pulse or autonomous environment action.
4. Review the four largest surviving tracked episode masses on an independent validation set with the same decoder, no refit. `evaluate(episode|None)` must return `FunctionalEvaluation(losses, mesh_events)` for the same ordered rows. Every eventful row must have a finite NLL; an eventless row must have `None`. An eventless baseline blocks the review, and an eventless ablation is ineligible for functional credit. For fully eventful comparisons, measure mean paired NLL increase when removing that receipt's *current attributed FF share*. Require mean gain >= 0.002 nats and at least three examples with positive change > 1e-6. Neither threshold is a statistical significance test. Budget: 720 virtual ticks (12 validation examples x 12 ticks x five evaluations) per main run, when all evaluations are available. All virtual evaluations start from the same full runtime snapshot; restore is checked by exact recursive comparison of exported runtime states. Candidate evaluation is charged before invocation, even if it fails. No final test examples enter selection. Reports distinguish all available episodes, shortlist, evaluated entries, and all omitted entries.
5. At most one proposal. `sleep_tick` is an explicit external call immediately after a real `life.tick`, with the actual minimum zone release and maximum effective zone load. Only NREM with min release >= .65 and max load <= .35 admits a transfer. The host clock is supplied by the caller, not advanced by the controller. The proposal binds both FF physical state and a caller-supplied stable `operator_binding()` fingerprint. I-19's native driver fingerprints its decoder, recurrent mesh, routing, cortical projections, interneuron matrices and dendritic projections; this explicit set is not a fingerprint of all dynamic organism state. Native capture also rechecks topology counters, generations, surviving episode shares, expiry, current tags and cues. A stale physical or functional proposal is rejected. Capture uses the I-17 transactional undo and transfers at most the recorded episode share, factor .5. No second decoder, no new spike clock, no synthetic change of chemistry. `cancel_proposal()` discards an outstanding proposal. A new review requires a new confirmed episode.

The controller is an exclusive trusted synchronous research interface. In particular,
`ablate_share` is a destructive intervention and must only be invoked inside a
caller-owned full snapshot/rollback scope. The required `operator_binding` callback
must fingerprint every learned parameter that defines the evaluator's function;
the generic controller cannot infer or certify completeness of that caller-supplied
set. The provided I-19 driver enumerates the currently used parameter paths and
independently verifies full exported runtime restoration. It cannot establish
causality of all learning changes, only conditional necessity of the tracked share
at the tested snapshot. The caller must prohibit competing learning and native
replay until capture. A real positive FEC admission in the full host has NOT yet
been observed. The review remains experimental and opt-in.

## Experiments

Run in the project root (CPU, PyTorch; prior test-only PyArrow import placeholder
is not used for any corpus access):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_unified_19.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_unified_19.py --mass-only
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_unified_19.py --diagnostic-only
```

Seeds 3407 and 3511, reduced actual host 3x64, 48 synthetic cue presentations per
seed, three classes, 12 ticks per presentation. 12 separate validation samples,
24 final test samples per seed. The test samples are held out from fitting and
selection, and used for before/after comparison. Criticality control disabled,
native replay queue empty, ordinary host training inactive in sleep. Native
calcium mode from I-13 enabled. Main two branches start from exactly the same
trained host snapshot: rest only and functional admission. Mass-only control
repeats training deterministically, chooses the largest receipt irrespective of
FEC and transfers at the first natural qualified NREM tick. The diagnostic run
repeats the training and selection and separately ablates all tracked shares and
all FF fast weights on validation, not on final test.

## Results

The numerical results below are the previously recorded I-19 experiment, before
the I27 event-availability and functional-operator-binding contract. They were not
rerun under the stricter contract and must not be cited as validation of it.

- 150/150 regression tests, 8 new. Controlled positive test uses actual native
  GenesisSynapse.learn and a deliberately sensitive direct scalar head; wrong
  initial prediction is allowed to yield a later useful acquired share. It selects
  and captures the useful share, rejects stale, expired and unsupported operations,
  null evidence, insufficient budget, and repeated review. This is not a native
  cortical-decoder positive result.
- Main: 96 confirmed training receipts, 8 individual FF-share interventions,
  1,440 virtual review ticks. No candidate qualifies (all paired mean NLL effects
  below 5e-9 in absolute value). Both seeds have natural eligible NREM windows
  (1655 and 1656 ticks); all four branches wake at 3000 physical sleep ticks.
  Functional and rest-only results are identical (25/48 final correct, versus
  30/48 before sleep); no weight transfer in either. The difference from pre-sleep
  is not evidence that sleep erases weight memory: dynamics differ and FF weights
  remain unchanged.
- Mass-only: on seed 3407, 117 actual transfers at physical tick 579, slow L1
  0.0369187463; on seed 3511, 55 at tick 578, slow L1 0.0156502537. Total 172
  transfers; max local conservation error 9.313225746e-10. Both wake naturally;
  the 48 test predictions, losses and measured physiology match rest-only branch.
  No functional superiority; transfer admission is physically possible in live
  NREM even though the FEC candidates were rejected.
- Group diagnostic: maximum absolute NLL change when removing ALL registered
  shares is 3.19e-9; when zeroing ALL FF fast weights it is 8.34e-5. There is no
  evidence of a substantial FF-fast contribution to the tested validation task.
  This does not prove all FF memory is useless. Slow FF, FB/recurrent, SEM,
  other cortical changes, and decoder contributions were not isolated.
- Across three independent repeats of the training per seed: 288 observed
  episodes (96 per experiment), 3,456 actual training ticks and 18,000 actual
  sleep ticks. 4,320 review ticks and 864 group diagnostic ticks, plus 3,456
  before/after evaluation ticks. Virtual inference is rolled back; these are
  executed model ticks, not additional real-life clock advancement.

## Limitations and next step

No natural-language results, no new corpus split, no freely generated text.
Only two reduced CPU seeds, reused synthetic generator with new random seeds;
small validation and test samples. The four-largest-mass candidate shortlist
can omit useful receipts. Budget counts virtual ticks but excludes CPU/GPU
scans, hashing, full snapshot costs, training and actual physiological cost of
virtual work. New controller state/proposals are not persisted in checkpoint.
No autonomous REC reward update, no joint SEM credit, no active native replay
in the experiment, no endogenous CRR scheduler. Successful mass-control capture
is a live post-tick addressable transfer, not full sensory reactivation or
functional benefit. No claim that all FF plasticity is dispensable. I-17/18
limitations of raw tensor mutation and owner discipline remain.

I-20 should trace and intervene on *other* acquired changes, distinguishing
fixed decoder, FF slow/fast, FB/recurrent, mesh learning and SEM temporal
features, before investing more in FF consolidation. Test matched temporal
prediction tasks with genuine dependence on history and compare acquisition,
retention, and functional ablation. Move to joint FEC/SEM/REC only after
positive representation-level evidence on a held-out task.
