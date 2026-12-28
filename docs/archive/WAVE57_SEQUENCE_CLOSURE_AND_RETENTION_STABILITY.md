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
