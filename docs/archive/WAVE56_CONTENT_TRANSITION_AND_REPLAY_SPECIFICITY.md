# Wave56 — Content-Transition Credit & Replay Specificity

2026-12-28 — research branch; diagnostic only. No automatic release,
checkpoint modification, archive connectome or production-policy change.

## Prior evidence

Wave55 gave partial prompt-only onset recovery and 50% fresh replay
captures, but zero exact trained recall. Reinspection of its native
JSON shows that **all correct teacher continuation predictions were
the shared period**: 4/6 native, 5/6 position-aware; the differentiating
second token was correct 0/6 in both arms. In this synthetic fixture
the two answers are "Agent 1." and "Person 2."; the second token carries
identity, not verb semantics. A position class alone cannot distinguish
it from a shared suffix.

## Training-only structural transition credit

A pinned plan derives position categories using only the explicitly
selected training responses. At continuation offsets having at least
two responses: multiple target values designate a distinct transition;
one common value designates a shared transition. Single observations
remain unresolved. Onset and EOS stay separate. These labels describe
structural differences in the training panel, not linguistic semantics,
punctuation or universal token types. A token may play different roles
at different offsets. Verify exact teacher key, prefix, target and EOS.

Compare three independent arms from the identical learned source:

1. **position_aware**: unchanged Wave55 gain.
2. **transition_balance**: that same observer and base gain, except
   a missed distinct target may receive the original bounded native gain,
   and a correctly predicted shared target with a prior genuine scored
   success at the same offset/token is damped by half the Wave55 factor
   (floor 0.25 of native). Incorrect shared targets retain Wave55 credit.
3. **transition_contrast**: same additional gain policy plus bounded
   Wave52 native CE negative-error redistribution (fraction 0.5) on
   a missed distinct target when the actual native argmax is a shared
   training token, EOS or immediate repetition. Neither target positive
   credit nor total negative mass increases; native winner identity and
   the actual consumed update receipt must reconcile. No contrast on
   correct, eventless, shared, onset or EOS targets.

Targets and structural labels first affect control AFTER the physical
native forward prediction. Free generation gets the prompt only.
No extra SLL update, extra physical tick, alternative decoder, logit
adjustment, mask, fake event, or target-dependent inference gate.
Report actual NLL, target rank and margin, correctness, applied gain,
native mass/foil audit, committed prefix and EOS separately.

## Replay specificity (independent of teacher credit)

Reuse Wave55's fresh/carried outer balance, native positive-transfer
preview, local capture kernel, paired ATP/adenosine energy gate and NREM
cadence. Pin actual new wave56 presentations by admission tick and
exact consumed teacher receipt; identify each by durable native event
ID, event position and target ID. For **fresh_specific**, ONLY reorder
the fresh candidates: first seek positively unserved missed distinct
transitions, then other unserved distinct transitions, then lower
actual positive address counts; stable original priority breaks ties.
The carried ordering and outer fresh/carried debt are unchanged.
If a preferred cue has no currently positive preview, the native scan
falls back to the next eligible record. Only real positive transfer
updates coverage, never preview or zero transfer. No priority/queue
rewrite, fabricated event, change to transfer law or extra sleep.
An address specifies the selected cue receipt, not proof of an
episode-specific engram or causal attribution of individual weights.

## Native experiment

Each of three credit arms has 3 rounds of 2 lessons, 16 physical ticks
per lesson including read-first query preparation and the existing
costed calcium feedback. From each trained endpoint compare awake hold,
fresh balanced and fresh specific, with four matched 8-tick natural
cycles or holds. No forced wake. Independently pinned protected panel
contains two prior unrelated cases plus two disjoint dev-component
role-query cases, none used for teacher control. Exact state rollback,
fixed clock and wall-time budgets, native NREM transfers & conservation
audit, source and per-branch hash reconciliation. Evaluation distinguishes
correct teacher predictions, prompt-only committed distinct transitions,
complete response+EOS, already-known retention, and protected cases.
No policy promoted automatically. Wider tiny-fixture panel still does
not establish full-checkpoint, semantic or production quality.

Local pure regression Waves41–56: **116 tests passed**.
The native CPU gate passed, and the actual artifact was independently inspected.

Files: `ziwago/organism/transition_credit.py`,
`ziwago/scco/replay_specificity.py`, `ziwago/scco/fresh_replay.py`,
`tools/probes/transition_replay.py`, `tools/probes/contextual_sequence.py`,
`tools/probes/context_learning.py`.

## Measured native result (source commit 2693f6c)

[CI #564](https://github.com/GitMaxer/lane1beta/actions/runs/52302930168)
and [complete native JSON](https://github.com/GitMaxer/lane1beta/actions/runs/52302930168/artifacts/18053191677).
Compilation, full test-module collection, the Wave56 native test and
artifact upload passed. Both source hashes restored. All three lesson
schedules and 36 retention waits matched: 576 Wave56 physical ticks
(288 lesson + 288 wait), plus 72 base training ticks = 648. Evaluation
executed 3,800 rollback ticks. 24 natural cycles (2 NREM, 2 REM, 4 awake
ticks each) and 12 awake controls, no forced wake or extra replay ticks.

| Pre-update teacher evidence | Wave55 position | Transition balance | Transition contrast |
|---|---:|---:|---:|
| Scored / planned | 23/24 | 23/24 | 24/24 |
| Correct onset | 0/6 | 0/6 | 2/6 |
| Correct distinct transition | 0/6 | 0/6 | 1/6 |
| Correct shared transition | 5/6 | 4/6 | 5/6 |
| Correct EOS | 6/6 | 6/6 | 5/6 |
| Mean distinct NLL (scored) | 2.66373 | 2.63752 | 2.50126 |
| Mean distinct rank (1 best) | 4.0 | 4.0 | 3.0 |
| Mean distinct target minus winning logit | -0.66361 | -0.56806 | -0.34109 |
| Actual distinct contrast updates | 0 | 0 | 5 |
| Summed distinct gain | 8.25575 | 9.43797 | 9.95691 |
| Summed shared gain | 7.50707 | 5.82713 | 5.37931 |
| Calcium-acting ticks | 48 | 48 | 48 |
| Summed pump load | 38.60729 | 38.60988 | 38.73792 |

All five applied contrast receipts preserve the target positive mass
exactly and negative mass to a maximum observed difference 1.19e-7.
The observed wrong winners were two EOS, two shared periods, one
repetition of the preceding onset. This is not a new inference bias.

### Prompt-only generation (actual committed EOS required for exact)

| Exact training cases / 2 | Wave55 position | Transition balance | Transition contrast |
|---|---:|---:|---:|
| Round 1 | 0/2 | 0/2 | 0/2 |
| Round 2 | 0/2 | 1/2 | 1/2 |
| Round 3 | 0/2 | **2/2** | **2/2** |
| Correct committed distinct transition, round 3 | 0/2 | 2/2 | 2/2 |

The trained responses after round three in both new arms were exactly
`Agent 1.` and `Person 2.` with committed native EOS. In the contrast
arm, round two already committed both distinguishable second tokens but
one response omitted the period. The previous arm's responses were
`...` and `Person..`. This is a genuine free-generation improvement in
this fixture, not just teacher argmax improvement. It does NOT prove
semantic abstraction: the differentiating continuations are identity
tokens (1 and 2). All four protected cases were incorrect at baseline
and throughout; no known protected retention denominator and no
held-out generalization demonstrated.

### Replay and repeatable recall

| Credit / policy | Positive fresh / carried | Total applied L1 | Distinct fresh L1 |
|---|---:|---:|---:|
| Wave55 / fresh balanced | 4 / 4 | 0.01200170 | 0.00659042 |
| Wave55 / fresh specific | 4 / 4 | 0.01200170 | 0.00774666 |
| Balance / fresh balanced | 4 / 4 | 0.01887597 | 0.01109950 |
| Balance / fresh specific | 4 / 4 | 0.01887597 | 0.01258240 |
| Contrast / fresh balanced | 4 / 4 | 0.02156462 | 0.01411364 |
| Contrast / fresh specific | 4 / 4 | 0.02156462 | 0.01543721 |

All 48 physical captures were positive, 24 fresh and 24 carried.
Queue removal matched attempts exactly; all audits had zero
out-of-cue changes, zero consumption without transfer, and zero maximum
sum error. Minimum paired zone release 0.737947 vs 0.2 native floor.
Fresh-specific did not increase total transfers or final distinct address
coverage: both policies captured two distinct transitions and two
onsets per trained arm. It captured both distinct addresses within the
first two cycles (instead of three) and increased actual L1 associated
with distinct fresh cues by 17.54%, 13.36%, and 9.38%, respectively.
This is selection/capture specificity, not proof of episode-exclusive
weight attribution.

| Exact known trained responses / 2, contrast credit | Cycle 1 | Cycle 2 | Cycle 3 | Cycle 4 |
|---|---:|---:|---:|---:|
| Awake hold | 2 | 2 | 1 | 1 |
| Fresh balanced | 2 | 1 | 0 | 1 |
| Fresh specific | **2** | **2** | **2** | 1 |

Fresh-specific retained both exact learned responses for three cycles
vs one for fresh balanced and two for awake hold. Over all four cycles,
correct-case observations were 7/8 vs 4/8 and 6/8; final exact retention
was 1/2 in all three waits. Distinct beginnings/transitions themselves
were retained 2/2 throughout the specific and awake-control branches;
the fourth specific-wait response lacked a terminal period. Balance-only
retained 1/2 exact throughout each wait (awake control switched which
case was correct at the fourth hold). Wave55 exact retention remains
undefined because there were no known full responses before waiting.

Outcome: **native learned full sequences and early address-specific
retention confirmed on one bounded fixture**. No sustained complete
retention or protected generalization demonstrated. The contrast arm
lost one correct EOS teacher prediction; shared terminator credit is now
a potentially weak link. Next experiment should separate shared suffix
closure from EOS and test longer delays plus several disjoint trained
and protected families without leaking evaluation targets. Until wider
verification, all mechanisms remain diagnostic default-off.
