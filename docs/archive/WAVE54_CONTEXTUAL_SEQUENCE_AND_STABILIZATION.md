# Wave54 — Contextual Sequence Learning & Physiological Stabilization

**Opt-in native research protocol, not a released live policy.** Wave53 acquired
both correct free onsets but not full answers; its second round was silent in
all four prompts. The native/contrast arms agreed: in the first position across
four prompts, 32 valid zone/physical-tick rows, zero suprathreshold cells, zero
refractory/metabolic suprathreshold blocks, min ATP 0.902908, Ca 7.016834–7.182351
and AHP conductance 0.280606–0.287228. Round 1 had 48 suprathreshold events,
round 3 had 28 (different numbers of actual frames). These are native model
units, not biological calibration. Silence was upstream of the event gate;
AHP and tonic inhibition are hypotheses, not established causes.

## Exact-anchor causal localization

`run_context_learning(..., disposable=True, compare_contextual_sequence=True)`
starts with the same deterministic two-round joint training and pinned role
addressing source as Wave53. Reproduce the first two Wave53 read-first onset
rounds, then compare the existing read-only native baseline, AHP 0.80 block,
and 0.75× tonic GABA interventions using the same silent before-image. Record
actual first-window activity, Ca, AHP, ATP, physical/selected ticks, and complete
free-generation decisions. Native recovery dwell remains bounded; early event
recovery may shorten actual execution. Do not select a policy using this panel.

## Two independent training factors

Four exact-before-image arms use the **same query, past teacher prefix,
physical token windows, schedule, reward timing and native local cortical
learning**. The first factor controls SLL teacher credit, and the second
controls only the AHP effector. No contrast redistribution in this experiment.

| Arm | SLL credit | AHP intervention |
|---|---|---|
| onset_native | first content only | none |
| sequence_native | all content + final EOS | none |
| onset_feedback | first content only | gated native AHP relief |
| sequence_feedback | all content + final EOS | gated native AHP relief |

Every arm presents all past teacher prefixes to the native physical state;
only full-sequence arms teach their next token. `without_prediction_credit`
prevents the onset-only control's continuation/EOS positions from creating a
pending teacher stamp; no fabricated zero loss. This is an onset-*credit*
control, not an exact reproduction of the onset-only Wave53 physical schedule.
One prompt-only fixed theta prep before reward, frozen hippocampal learning,
then a complete constant physical window per token, native SLL CE only once
per admitted next-token target. No extra recovery windows during these matched
lessons; all positions, including eventless ones, retain their denominators.
EOS is an ordinary final teacher target, never masked, forced or context-added
at inference. No new hippocampal episode is stored. Read-only free generation
remains unactuated, without ngrams or active inference; report longest exact
committed prefix, full surface, actual learned EOS and adjacent repeats, in
addition to strict answer correctness and unavailable states.

## Bounded feedback (model-unit experimental thresholds)

The `PhysiologicalStabilizer` exists only inside the owner-bound training scope.
At the native chemistry→cortex context boundary, use strictly previous tick
active-zone mean Ca and global spike occupancy, current post-advance ATP and
adenosine, awake phase and actual plasticity admission. A pulse requires Ca ≥
5, prior total spikes ≤1% of all cortical cells, minimum ATP ≥0.75 and greater
than the native energy threshold, max Ado ≤0.35. Only set the already supported
AHP receptor block to 0.80 if native block is lower or absent. Never reduce a
higher native block. At least one intervening tick without a pulse is required;
query prep, nonplastic/sleep ticks, stale evidence, chemistry-off and low-energy
states are protected. Native weights, receptor pools, calcium, ATP, thresholds,
spikes and logits are not directly written. All real decisions and physical
frames are recorded. Fixed thresholds are predeclared hypotheses, not tuned to
protected cases. The native metabolism receives physical measured load next
tick. Any gain still needs the actual native event and teacher credit.

## Retention and provenance

Three rounds of matched teacher schedules are checked with prompt-only free
recall after each. From each learned endpoint compare TWO bounded natural
sleep cycles vs equal eight-tick awake holds, continuing only if awake (no
forced wake). Enable native tagged replay audit for both. Every *actual*
scored admission carries a presentation-unique diagnostic ID in its native
receipt, preserving original corpus event address and priority. Hash the
actual replay rows before/after each wait; reconcile multiset removals with
native replay attempt counts and distinguish older base rows from Wave54
presentations. Removal alone does not prove positive transfer for that row;
report native tagged transfer/audit independently. No replay row fabricated.
No protected baseline acquisition is asserted if none is exactly correct;
no vacuous retention score. All branches and original anchor restore exactly.

## Verification

`tests/test_wave54_contextual_sequence.py` checks pure control/accounting rules.
`tests/test_wave54_native_contextual_sequence.py` measures the real deterministic
tiny Flat, reversible synthetic codec, unengineered -50 mV threshold base and
shortened phase durations. CI uploads `wave54-native-contextual-sequence` JSON.
No checkpoint promotion, automatic live actuator policy, protected fit or
surrogate claim. Full organism checkpoint transfer, more independent seeds,
a genuinely known protected panel and long-duration retention remain gates.

## Observed first-stage result (2026-12-28)

[Source ca66245](https://github.com/GitMaxer/lane1beta/commit/ca6624588f730440870d1365d06fb9c9d25e8482),
[Tests #548](https://github.com/GitMaxer/lane1beta/actions/runs/52297267142),
[raw artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52297267142/artifacts/18049289891).
Dedicated native test passed; 72 base + 42 silent-state reproduction + 384
matched learning + 128 matched retention = 626 physical ticks, another 1794
executed evaluation ticks. Exact rollback verified. The unchanged unactuated
silent state had 0/4 first events. AHP 0.80 restored 4/4 (297 emitted
suprathreshold events, 302 refractory-blocked of 599 suprathreshold events),
with observed conductance 0.12451–0.12920 instead of 0.28061–0.28723.
0.75× tonic GABA restored 0/4. The restored AHP responses were incorrect:
`Agent Agent`, `Person Person.`, `Agent Agent Agent Agent`, `Person Person Person`.
This causally implicates AHP in the silence on this state, not all failure
modes; the AHP challenge also produced a large burst/refractory cost.

| Arm | Scored onset /6 | Scored continuation /12 | Scored EOS /6 | Training AHP pulses | Final train full exact /2 |
|---|---:|---:|---:|---:|---:|
| onset_native | 3 | not taught | not taught | 0 | 0 (one unavailable) |
| sequence_native | 3 | 9 | 5 | 0 | 0 |
| onset_feedback | 6 | not taught | not taught | 23 | unavailable both |
| sequence_feedback | 6 | 10 | 4 | 23 | unavailable both |

Training budgets exactly 96 ticks/arm. In full sequence the number of scored
positions rose 17/24 → 20/24, but final free native sequence emitted `.` for
both trained questions; feedback sequence was completely silent after every
round without the actuator. Round 1 feedback training emitted 749 vs 104
suprathreshold events (full sequence), 82 blocked refractory vs zero; final
unactuated Ca range 9.621–10.296 and min ATP 0.8811, compared with Ca
6.763–6.941 and min ATP 0.89596 in the native full-sequence control. This is
consistent with an AHP relief / calcium rebound loop, not stabilization.
Neither native full-sequence credit nor AHP feedback restored full answers;
additional EOS/period credit can dominate early content. Correct onset after
onset-native is not acquisition of continuation. Both protected cases were
never exactly correct; retention denominator remains undefined.

All 8 sleep cycles and corresponding awake holds completed (2 NREM, 2 REM,
4 awake ticks per sleep cycle). 16 real replay attempts across sleep arms,
zero on holds. All 16 removed entries reconciled by actual queue hashes;
all were OLD base entries, zero new Wave54 presentation IDs consumed in
these short cycles. All 16 captures had positive transfer; audit recorded
zero consumed-without-transfer and zero changes outside the cue. No new
training cohort consolidation can be inferred from these captures. This
reveals a separate replay scheduling/age bottleneck.

## Follow-up — costed calcium feedback (Wave54.1)

The initial negative result warrants a separate factor level, not a promotion
of AHP forcing. Extend the factorial by `onset_calcium` and `sequence_calcium`
under exactly the same schedule and exact source. The controller now has
three modes: observe, AHP pulse, calcium clearance. The new mode uses
**only** the existing calcium clearance effector (`scco_ca_scale=8.0`) with
actual positive pump cost (`scco_ca_cost=4.0`, matching the pre-existing
costly sensitivity setting). It never changes AHP directly. Use prior Ca ≥5
and identical awake, plastic, fresh-evidence and post-advance energy/adenosine
holds, irrespective of spike occupancy. No competing native metabolic policy
may be stacked. The native neuron handles clearance; `_observe_cortical_load`
charges actual extra removed trace, not a constant fabricated cost. Record
per-active-zone actual applied scale, measured removal, pump load and native
total load at the same physical tick; enforce charged load reconciliation.
The original four arms remain unchanged, with the same diagnostic receipts.
The follow-up re-tests native free generation without the actuator, both full
sequence and onset-only, and the same two short sleep/awake cycles. This is a
new preregistered mechanism hypothesis after an observed failure, not a claim
that pump feedback succeeded. No tuning on expected protected responses.

## Observed costed-calcium follow-up (2026-12-28)

[Source 348fdb2](https://github.com/GitMaxer/lane1beta/commit/348fdb20acc1a1dd03a1da611e8164606ea1479c),
[Tests #549](https://github.com/GitMaxer/lane1beta/actions/runs/52298253909),
[raw native artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52298253909/artifacts/18049259652).
Native test passed (scope restoration and actual cost checks included),
source remained intact. All six schedules were 96 physical training ticks,
with 72 base + 42 localization + 576 lessons + 192 waits = 882 ticks; 2624
additional executed free-recall ticks. Original four-arm measurements
reproduced. Two cycles per arm naturally completed; all controls stayed awake.

| Full sequence arm | Scored onset /6 | Scored continuation /12 | Scored EOS /6 | Scored total /24 | Final free first events /4 | Final exact train answer /2 |
|---|---:|---:|---:|---:|---:|---:|
| native | 3 | 9 | 5 | 17 | 4 | 0 |
| AHP pulse | 6 | 10 | 4 | 20 | 0 | both unavailable |
| costed calcium | 6 | 11 | 6 | 23 | 4 | 0 |

* The costed full-sequence arm applied the native pump at all 48 plastic
  teacher ticks (not query ticks). Across active zone-tick observations,
  measured EXTRA calcium removal totaled 9.6518222913 trace units; native
  pump load 38.6072891653 (4× removal), charged by the native metabolic load
  owner. The onset-only pump arm removed 9.7990284115, load 39.1961136460.
* At the final unactuated free recall, calcium range full sequence was
  5.4387–5.4684 with costed clearance, 6.7630–6.9411 native and
  9.6210–10.2961 with AHP pulses. Corresponding AHP conductance ranges
  0.21745–0.21864, 0.27039–0.27751, 0.38467–0.41167; min ATP 0.88006,
  0.89596, 0.88112. This is measured stabilization at an energy cost on
  this small fixture, not a proof of safety or benefit at real scale.
* In onset-calcium, scored onset credit 5/6 (native 3/6), no refractory
  blocked suprathreshold events in the three training rounds. Both trained
  onsets correct after round 3 (`Agent Agent Agent Agent`,
  `Person Person Person Person`) and retained after both natural sleep
  cycles (`Agent Agent Agent Agent`, `Person Person Agent` at cycle 2) and
  matched awake controls (2/2). Onset-native retained 1/2. All full answers
  remained incorrect. Neither protected baseline answer was exactly known.
* Full-sequence-calcium reached 23/24 scored positions with only one missing
  continuation, and native pre-update EOS correct 6/6. However onset
  teacher argmax correct was 0/6; final free answers both `.` followed by
  learned EOS. More event availability/teacher loss improvement is not
  enough to overcome position imbalance or ensure full sequence recall.
* All 12 sleep cycles (24 real replay attempts, zero control attempts)
  completed with positive located transfers and no consumed-without-transfer
  or changes-outside-cue audit violations. Queue accounting reconciled all
  24 removals as OLD base entries; **none** of the new Wave54 presentation
  cohort was replayed in the bounded test. Sleep benefit for new learned
  sequences is therefore unestablished. Onset-calcium sleep/awake
  differences in later tokens are not exact-answer retention or a sleep
  advantage.

### Next research gates

Costed Ca clearance is now a qualified physiological candidate, NOT a live
policy. Separate the next two bottlenecks: (1) position-aware native CE
balance (onset / continuation / natural EOS), context discrimination and
post-acquisition full answer tests; never mask EOS or fit protected prompts;
(2) age/cohort-aware native replay allocation with verified positive transfer
for old and newly acquired events, equal physical budgets, known protected
baseline and multiple cycles. Require independent seeds, calibrated cost
sweep and actual checkpoint transfer before any live change.
