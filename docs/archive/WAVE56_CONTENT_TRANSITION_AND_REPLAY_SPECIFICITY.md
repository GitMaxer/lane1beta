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
Native CPU action is the independent physical measurement; results
will be recorded only from the actual artifact.

Files: `ziwago/organism/transition_credit.py`,
`ziwago/scco/replay_specificity.py`, `ziwago/scco/fresh_replay.py`,
`tools/probes/transition_replay.py`, `tools/probes/contextual_sequence.py`,
`tools/probes/context_learning.py`.
