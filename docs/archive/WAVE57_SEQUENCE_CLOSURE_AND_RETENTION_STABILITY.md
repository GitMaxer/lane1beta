# Wave57 — Sequence Closure & Long-Term Retention Stability

2026-12-28 — research branch; diagnostic only. No release, production
policy enablement, master checkpoint or archive connectome modification.

## Why this wave

Wave56 contrast produced both complete learned sequences in the tiny
synthetic fixture (Agent 1. / Person 2.), but by cycle four the specific
replay arm retained the two distinct prefixes and only one complete
answer: the second lacked the terminal period. Both EOS and final
surface credit must be measured independently. A correct prefix is not
a correct complete response, and an EOS prediction does not certify
that the answer was completed.

## Native sequence closure credit

Wave56 contrast remains the exact teacher control. Compare it to
boundary-aware balance (gain only), and balance plus boundary contrast.
The terminal surface token is the last supervised non-EOS token,
regardless of its identity; it is not assumed to be punctuation.
The EOS target remains a separate boundary. Interior credit, including
Wave56 distinct transition contrast, is unchanged.

After a real native prediction, measure the target logit minus the
strongest **other** native logit (positive even for a confidently correct
top token; zero on ties; negative on a miss). At an eventless position
no margin or fabricated loss is supplied. Below the engineering margin
threshold 0.15, recover only previously damped native gain: surface
floor 0.55–0.70, EOS floor 0.45–0.65, interpolated by current deficit
and moderated by the prior scored boundary/token margin EMA. Never
exceed the original native physiological gain; strong boundaries and
all interior positions are identical to the Wave56 policy. For
closure_contrast, shift at most a 0.25 fraction of existing negative CE
mass to the actual mistaken winner when the terminal surface competes
with premature EOS or repeated prefix, or EOS competes with the last
surface token. Reuse the already audited native contrast kernel, not
another update or a logit intervention. Track target and negative mass,
actual foil identity, scored margin, gain change and teacher error.

The teacher-only plan sees only independently pinned train responses.
Free generation never sees target, boundary or replay debt labels.
No forced punctuation/EOS, no masks, alternative decoder or output
post-processing. Diagnostic grading is strictly after generation
and distinguishes missing final surface, wrong final token, overrun,
incomplete EOS and interior misses.

## Closure-specific replay

Keep the outer Wave55 fresh/carried balance, original replay clock,
paired-zone energy gate, positive native preview and capture audit.
Pin each actual admitted receipt by event/position/target, admitted
physical tick, boundary and native competition margin. Reorder only
fresh candidates: positively unserved addresses first; then least
served lane (distinct interior, final surface, EOS, onset, other).
Within a lane prefer weak evidence; native priority is the stable
tie-break. Only an actual positive capture increments coverage. If a
preferred cue is ineligible the native capture preview may select
another. Native priorities/queue, tags, transfer and retained state are
untouched outside the established physical capture pathway. This is
cue-specific scheduling, not proof of synapse-exclusive engrams.

## Matched native protocols

- Focused: exact Wave56 pair from one train component; 3 credit arms,
  3 rounds of 2 lessons, then 8 matched 8-tick natural sleep/awake
  cycles for each independent wait arm.
- Multifamily: 4 train cases from 2 disjoint train components, same
  teacher contract but two predeclared arms Wave56 vs full closure
  contrast (no held-out fit); 3 rounds of 4 lessons, then 6 matched
  8-tick natural cycles. Independent 6-case protected panel includes
  prior unrelated prompts and 2 dev + 2 reserve cases.
- Each trained before-image branches into awake hold, Wave56 fresh
  specific replay, and fresh closure. No forced wake, synthetic ticks,
  or extra replay attempts. All speculative prompt-only evaluations
  roll back. Match source hashes, lesson ticks, queue removals, energy
  gates and audits. Report protected generalization separately from
  known-case retention (undefined for an empty known denominator).
- These are bounded tiny-fixture elapsed ticks, not hours or biological
  long-term memory claims. Local pure contracts/regression Waves41–57:
  **122 passed**. Native CI determines actual experimental efficacy.

Files: `ziwago/organism/closure_credit.py`, `ziwago/scco/closure_specificity.py`,
`tools/probes/sequence_closure.py`, `tools/probes/transition_replay.py`,
`tools/probes/contextual_sequence.py`, `tools/probes/context_learning.py`.

## Measured native results — focused

Source commit [e65977a](https://github.com/GitMaxer/lane1beta/commit/e65977a2c804f88a4ea721980ed4bd2d87cc7301),
[Tests run #634](https://github.com/GitMaxer/lane1beta/actions/runs/52346056785),
[focused JSON artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52346056785/artifacts/18069973935).
The native test passed, including source restoration, equal-budget and
physical capture assertions. Actual 864 physical ticks in the closure
comparison (each credit arm: 96 training + 3 x 64 retention); the base
probe used 72 physical training ticks and the total diagnostic evaluation
used 6,404 ticks, rolled back. Initial 0/2 exact train, 0/4 protected.
Both closure credit arms reached exact 2/2 at round two versus 1/2
for Wave56; all were 2/2 at round three.

| Credit | Exact by training round | Final surface teacher correct | Mean native surface margin | Additional surface gain positions | Additional boundary contrast |
|---|---|---:|---:|---:|---:|
| Wave56 | 0,1,2 | 5/6 | 0.051827 | 0 | 0 |
| Balance | 0,2,2 | 6/6 | 0.122734 | 3 | 0 |
| Contrast | 0,2,2 | 6/6 | 0.117243 | 3 | 1 (EOS vs repeated last surface) |

| Credit | Wait | Exact train counts (cycles 1–8, of 2) | Exact /16 | Missing last surface | Interior miss | Positive captures (fresh/carried) |
|---|---|---|---:|---:|---:|---|
| Wave56 | awake | 2,2,1,1,1,1,2,1 | 11 | 4 | 1 | 0/0 |
| Wave56 | specific | 2,2,2,1,1,1,2,2 | 13 | 3 | 0 | 5/4 |
| Wave56 | closure | 2,1,0,1,1,2,1,1 | 9 | 6 | 1 | 5/4 |
| Balance | awake | 2,2,1,2,2,1,2,1 | 13 | 1 | 2 | 0/0 |
| Balance | specific | 2,2,2,2,2,1,2,2 | 15 | 1 | 0 | 4/4 |
| Balance | closure | 2,2,1,2,2,2,1,1 | 13 | 1 | 2 | 4/4 |
| Contrast | awake | 2,2,1,2,2,1,2,1 | 13 | 2 | 1 | 0/0 |
| Contrast | specific | 2,2,2,1,1,1,2,2 | 13 | 3 | 0 | 5/4 |
| Contrast | closure | 2,2,1,1,1,2,2,1 | 12 | 3 | 1 | 5/4 |

Best observed combination: boundary **balance + prior specific replay**,
15/16 (93.75%) repeated exact observations vs 13/16 (81.25%) control,
not independent samples or an effect-size estimate. The two complete
answers were present in seven cycles out of eight. Each sleep arm had
32 awake, 16 NREM, 16 REM ticks; the awake control had 64 awake ticks.
Final known train retention is 2/2 in all specific arms and 1/2 in all
awake/closure arms. All protected cases stay non-exact across cycles;
protected known denominator is empty, hence retention is undefined,
not evidence of no forgetting or generalization.

The speculative closure scheduler did increase fresh boundary lane
coverage (including an actual EOS capture in each corresponding arm),
but was inferior to prior specific replay at the same tick budget,
identical counts and total applied transfer L1 within each credit arm
(Wave56 0.02158009; balance 0.02134882; contrast 0.02079826).
It can sacrifice useful onset/distinct cue ordering despite positive
captures. All attempts produced audited positive transfer with no
out-of-cue changes or consumed-without-transfer contacts. No automatic
policy selection. Prefer retaining closure balance as a candidate and
the prior replay ordering as control, not promoting either.

In balance + specific the first two fresh captures covered the two
different events' distinct transitions, then two onsets. Balance +
closure captured the first event's distinct, surface end and EOS in
the first three cycles, then the second event's onset, omitting its
distinct transition. All eight captures occurred in cycles 1–4;
none in cycles 5–8. The first cycle accounted for 0.018416 of the
0.021349 total transfer. This is measured scheduling and waning
capture opportunity, not proof of causal attribution to any one
contact or gate. Next prospective contrast: cover distinct transitions
across related events before diversifying boundary lanes, and measure
late eligibility/transfer decay separately from recall physiology.

## Measured native results — multifamily

[Multifamily JSON artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52346056785/artifacts/18072356238),
same source commit and run. Native contract passed, initial 0/4 train
and 0/6 protected exact; 672 physical comparison ticks (each credit
arm: 192 training + 3 x 48 retention), 142 base training ticks,
6,152 diagnostic evaluation ticks rolled back. Source restored.
Independent two-family fixture; **only Wave56 and closure contrast
were predeclared for multifamily**, not the focused balance winner.

| Credit | Exact by training round | Final surface teacher correct / scored | Mean native surface margin | Additional surface gain | Additional boundary contrast |
|---|---|---:|---:|---:|---:|
| Wave56 | 0,1,1 | 4/11 | -0.071077 | 0 | 0 |
| Contrast | 0,1,3 | 7/12 | +0.050084 | 5 | 5 (premature EOS) |

| Credit | Wait | Exact train counts (cycles 1–6, of 4) | Exact /24 | Final known retention | Positive captures (fresh/carried) |
|---|---|---|---:|---:|---|
| Wave56 | awake | 1,2,1,2,2,2 | 10 | 1/1 | 0/0 |
| Wave56 | specific | 1,2,2,2,4,3 | 14 | 1/1 | 4/4 |
| Wave56 | closure | 1,2,2,2,4,3 | 14 | 1/1 | 4/4 |
| Contrast | awake | 2,3,2,2,2,2 | 13 | 2/3 | 0/0 |
| Contrast | specific | 2,3,3,2,2,2 | 14 | 2/3 | 4/4 |
| Contrast | closure | 2,3,2,2,2,2 | 13 | 2/3 | 4/3 |

All 144 repeated train observations committed native EOS. Every
non-exact observation was an interior miss, not a pure final surface
or EOS error. Despite a two-case training improvement and five real
premature-EOS contrasts, the contrast policy did not improve aggregate
specific replay exactness (14/24 both), and ended with 2/4 absolute
exact vs Wave56's 3/4 (known denominators differ: 2/3 vs 1/1).
Neither closure wait schedule improved retention. Each sleep arm
had 24 awake, 12 NREM and 12 REM ticks; awake controls 48 awake ticks.
Specific replay covered four distinct fresh addresses vs closure's
one distinct, one surface end, one EOS, one onset. Total transfer L1
0.25684372 in both Wave56 sleep arms and 0.29136489 in both contrast
sleep arms (one fewer carried capture under closure). All captures
were positive and audited, matched wait ticks and restored state.
No protected exact recall out of six at any measured time; protected
known denominator undefined. Unrelated or held-out generalization
is not established.

## Interpretation and next gate

Wave57 establishes a measurable improvement in final-token teacher
margin and acquisition in these small, deterministic fixtures;
progress on durable retention is conditional, not universal. The
focused balance benefit is not a multifamily confirmation. Specific
replay is the stronger control, and closure lane diversification
alone is not sufficient. No release, no default change, and no
checkpoint promotion. A prospective next wave should compare
balance-only vs contrast on the multifamily fixture and more seeds,
measure event-level distinct-transition coverage before lane
diversification, diagnose early tag/capture opportunity exhaustion,
and isolate native retrieval physiology vs interior competition on
the longer wait. Retain the protected-panel/independent budget
and rollback contracts.

Raw report SHA-256 (uncompressed JSON):
- focused.json: `8f0b9784af2c558f8df453a7111c54ccabc43e11329779f7f7669c5ba90401a7`
- multifamily.json: `f5aa550c9579c0f5f2e0878faae33a96841bb9488f5d71f22a31bef46ca803cf`
