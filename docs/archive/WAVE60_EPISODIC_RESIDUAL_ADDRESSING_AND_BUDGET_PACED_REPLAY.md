# Wave60 — Episodic Residual Addressing & Budget-Paced Replay

2026-12-28 — independent native research, no checkpoint promotion or
default runtime change. Wave59 found query/pole cosine 1.0, identical
stored-pole and live-query hashes on all 152 comparable positions.
All five matched replay pairs spent .20 L1 in two adjacent captures,
with no superiority of persistence at that early budget.

## Preregistered causal protocol

### Previous-window contextual residual

* At each full native supervised forward window, snapshot its normalized
  64-D L5 cortical drive (the existing Flat pooled L5 vector) and actual
  presented-input hash BEFORE teacher update. Admit only finite positive
  activity with an eventful, subsequently consumed scored receipt, a
  unique native CA3 pole and resonance >= .985. Address by pole index,
  exact native pole digest and only the input prefix of that window.
  Check the observed trace prefix; do not address or save a target, logits,
  next-token value, or a proposed response. This is read-first activity,
  not an episodic label or a decoder weight.
* Owner-bound experimental bank, at most 64 addresses, most recent three
  admitted samples per address. Seal after acquisition and hash all entry
  provenance plus actual activity bytes. Keep unchanged across independent
  prompt-only measurements and retention branches. No checkpoint field.
* At position p>0, require prefix agreement with a unique highly resonant
  native CA3 trace. Retrieve past-window activity addressed by prefix[:p-1]
  (the previous forward window's input, not a future token). Independently
  require the actual preceding native eventful L5 from this same generation
  at that prefix; ambiguous duplicate speculative windows abstain.
* Remove the span of current syntax query, previous-token cue and existing
  apical cue with float64 Gram-Schmidt. Both stored and live residual ratios
  must be >= .10; abstain on zero/near-zero/missing evidence. The active
  intervention blends .25*clamped resonance of the selected unit residual
  into the existing apical context, retaining its norm. No extra physical
  tick or additional decoder route. Compare passive observation, stored
  residual and live previous-window residual, all with the same gate.
* Report actual past hashes, stored/live cosine, projection orthogonality,
  matched-onset and same-prefix input/score hashes, exact committed recall,
  cue norm and executed physical clocks. Passive observation must equal
  ordinary native prompt-only evaluation at the trained anchor. Repeat the
  three read-only controls after each final retention branch. Same prefix
  after different interventions need not imply the same internal history.

### Budget-paced replay

* Fix the Wave57 closure-contrast teacher (Wave59 extra credit gave no
  exact-recall benefit) and compare four retention branches from one
  exact trained checkpoint: awake hold; front-loaded persistent with
  .20 cap (Wave59 control); paced persistent; paced persistent with
  actual distinct-event mass debt.
* The paced arms release cumulative .20*k/6 at natural awake boundary
  before cycle k; carry forward unused allowance, never borrow a later
  allowance. Every subsequent release requires the preceding physical
  cycle's 8 ticks. Enforce the released cap via the exact native clamped/
  rounded preview before the write; reconcile actual L1 after capture.
  Do not advance queue or retry cadence on mass hold. Original native
  energy/cadence, qualified capture, contact audit and tag reserve apply.
* The mass-debt variant reorders only physically positive fresh distinct
  slots in the existing event-first order toward lowest prior actual
  distinct transfer L1, preserving all other slots and stable ties.
  Update debt only after positive native capture; never assign overlap
  to unique episode-owned synapses. This measures event-addressed capture,
  not proof of episode-exclusive weights.
* Compare total mass only if both actually reach .20 within 1e-6 and
  differ by <=1e-6. Report per-cycle release, applied mass, carries,
  opportunity profiles, actual event coverage and exact closure; no
  quality claim if mass is unmatched. No added sleep ticks.

Two seeded tiny CPU fixtures (19/20, 29/30), same previous Wave59
four TRAIN and six separately protected cases, two train families.
Read-first full acquisition: three rounds x four 16-tick lessons.
Four branches x six natural 8-tick cycles, 384 additional training/wait
ticks per seed. Bank and trained source rollback verified; no held-out
fit, no master checkpoint or production-policy change. Thresholds, bank
size, quota, and learning policy are engineering choices, not a general
optimum. Protected known retention is undefined if baseline has no recall.

## Verification

Source: [1bb62ff](https://github.com/GitMaxer/lane1beta/commit/1bb62ffddb54aeaa71fc10a0480414d755af2e63).
[Wave60 native CI 52359656537](https://github.com/GitMaxer/lane1beta/actions/runs/52359656537):
both jobs passed, each with 17 kernel/contracts and one full native
experiment. Locally 135 pure tests and compilation passed. Python syntax
and re-triggered Wave59 native CI passed; general repository Tests and
Wave58 jobs were still running at time of verification.
Actual artifacts (downloaded, SHA256 verified):
[primary](https://github.com/GitMaxer/lane1beta/actions/runs/52359656537/artifacts/18076483141)
(99ef086ea3d155d1ca2682edbf9e8c31c1432e1bd4b21a963f4a5d776ccee24c),
[replication](https://github.com/GitMaxer/lane1beta/actions/runs/52359656537/artifacts/18076139987)
(787ac9297c260f5867992e1f3ca3c28cf19d4d5d4217bb1bdea20ceda97e3066).
Both exact source restores passed. Additional physical training/wait
ticks 384 each; actual evaluation ticks 5598/6330.

## Measured native results: residual addressing

The sealed bank contains 16 addresses per seed; 46/48 actual windows
recorded in primary (one eventless, one zero/invalid L5), 44/48 in
replication (three eventless, one zero/invalid L5). No held-out vectors
entered the bank. Actual bank hashes reproduced through all branches.
Artifact path:
`arms.fixed.residual_replay.experiment.bank` and
`arms.fixed.residual_replay.experiment.lessons[*].positions[*].wave60_activity`.

At the matched trained checkpoint:

| Seed | Stored/live residual cosine (passive) | Stored residual ratio | Live residual ratio | Both applied | Different input / score hashes among both applied | Exact passive/stored/live /4 |
|---|---:|---:|---:|---:|---:|---|
| 19/20 | 0.1500713 | 0.9700 | 0.9876 | 8 | 8/8 and 8/8 | 3 / 3 / 3 |
| 29/30 | 0.1981403 | 0.9823 | 0.9875 | 8 | 8/8 and 8/8 | 2 / 2 / 2 |

Passive observer exactly matched ordinary generation. All onsets matched;
trained-panel executed clocks were 138/188 per arm. Actual native
score/mesh input changes compared with the equally gated live residual
establish a nonredundant intervention relative to Wave59's query clone,
not proof of episode-exclusive information or improved recall. After
four retention branches per seed, all 54/54 jointly applied positions
again had different native input and score hashes; stored/live exact
recall remained the same within every final branch. Some evaluation
clocks differed by 2 ticks after waits; clocks are reported, not forced.
Source: `reinstatement.summary` and
`retention.*.final_residual.summary` within the experiment.

## Measured native results: pacing

| Seed | Wait | Applied L1 | Positive cycles /6 | Fresh distinct events /4 | Exact after each cycle /4 | Repeated exact /24 |
|---|---|---:|---:|---:|---|---:|
| 19/20 | awake | 0 | 0 | 0 | 2,3,2,2,2,2 | 13 |
| 19/20 | front-loaded persistent | 0.199999999255 | 1 | 1 | 2,3,2,2,2,2 | 13 |
| 19/20 | paced persistent | 0.199999994598 | 6 | 3 | 2,3,3,2,2,2 | 14 |
| 19/20 | paced mass-fair | 0.199999994598 | 6 | 3 | 2,3,3,2,2,2 | 14 |
| 29/30 | awake | 0 | 0 | 0 | 0,2,2,2,2,2 | 10 |
| 29/30 | front-loaded persistent | 0.199999997392 | 1 | 1 | 0,2,2,2,2,2 | 10 |
| 29/30 | paced persistent | 0.191077248193 | 6 | 4 | 0,2,2,2,2,2 | 10 |
| 29/30 | paced mass-fair | 0.191077248193 | 6 | 4 | 0,2,2,2,2,2 | 10 |

Source: `experiment.replay.by_branch` and
`experiment.retention.*.cycles[*].recall`. Repeated observations are four
trained cases x six cycles, not 24 independent examples. Final recall
is 2/4 in every branch. Protected started 0/6 correct and remained
0/6, so known protected retention is undefined. After training, verbatim
primary train responses (in fixed panel order) were "Agent.", "Person 2.",
"Agent 3.", "Person 4."; replication "Agent..", "Person 2.", "Agent..",
"Person 4.". Primary cycle 3 case
`train/2ec9a94d210e1cfdabd8a3504e893c7ecada5c5a5e6eb49af0af10c628b8fd3e`
changed from "Agent.." (front-loaded) to "Agent 3." (paced). Other
cycles and final recall unchanged. All samples and free responses in
native artifacts above.

Primary mass match passed (difference 4.66e-9); there was a one-observation
transient gain, not a stable or replicated recall improvement.
Replication was not mass matched (shortfall 0.008922751807, 4.46% of
the .20 target). All six cycles positive in both paced seeds; no
overspend, no extra ticks, all queue/capture audits passed. The mass-fair
variant produced the exact same mass, coverage, and recall as ordinary
paced persistent on both seeds; no incremental benefit shown.

### Causal localization of the unmatched replication

Cycle 6 had only two NREM ticks (381/382), both energy-permitted.
Full configured .1 capture factors yielded respectively 0.018845212646
(distinct fresh) and 0.005565370433 (carried), total 0.024410583079 versus
0.033333334886 remaining released allowance. 70 positive native record
opportunities before the cycle, 68 after; not global tag exhaustion.
No later NREM slot in the 8-tick natural cycle. This identifies a
candidate allocation/physical slot bottleneck, not proof that any
individual alternative could fully fill the quota; preview the joint
capacity prospectively before changing policy. Native
`cycles[5].{phase_ticks, release, opportunity_before, opportunity_after, energy, native_captures}`.

## Decision and next research question

Retain the opt-in mechanisms for diagnosis; no production promotion.
Pacing reproducibly broadened physically positive cycle/event coverage;
the past L5 residual is now causally nonredundant but did not change
exact recall. Next test capacity-aware paced selection, using actual
positive previews and remaining physical slots to avoid underspending,
with fixed mass/clock controls and explicit cohort fairness. Independently
test residual-aware eligibility learning in the native teacher boundary
after sealing a train-only bank (no future-token lookup), comparing
learned residual use against passive and equally gated live-residual
training. Require independent retention and protected evaluation.
All engineering thresholds are fixed experimental choices on tiny
fixtures, not tuned or generalization-proven policies.
