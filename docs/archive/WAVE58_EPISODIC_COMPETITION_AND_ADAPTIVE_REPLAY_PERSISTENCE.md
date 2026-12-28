# Wave58 — Episodic Competition & Adaptive Replay Persistence

2026-12-28 — research only, no deployment, default policy change, or
master checkpoint mutation. Wave57 focused balance + specific replay
had 15/16 repeated exact observations; in the two-family contrast test
all 144 train observations committed EOS and every miss was interior.
New closure lane scheduling sometimes spent early slots on one event.
The number of positive capture opportunities also collapsed after the
first four cycles. This wave separates those problems prospectively.

## Native interventions

* **Episodic competition credit**: retain Wave57 closure balance,
  including its existing Wave56 distinct transition control. Additional
  contrast is requested only if a real wrong native prediction on a
  distinct interior position is another pinned TRAIN event's interior
  token at that position, and margin < 0.15. Reassign at most 0.25 of
  existing negative CE mass, verified by the native receipt; no boost
  beyond the original gain, no logits, new targets, or free-recall mask.
  Compare separately with balance and full Wave57 closure contrast.
* **Event-first replay**: give distinct fresh addresses of events with
  zero positive distinct capture first claim on eligible opportunities.
  Then prioritize unserved distinct addresses, address/event/lane debt,
  weak evidence, and native priority for ties. Outer fresh/carried
  fairness, exact actual admission receipts, native energy/cadence and
  eligibility preview remain unchanged. No queue priority write.
* **Adaptive tag reserve**: only during a weak fresh distinct capture
  when another *different*, unserved distinct event has a real positive
  eligible queued cue in the same scan. Reserve fraction = 0.5 times
  min(1, count of other such events / 2). On the existing native moved
  contacts, with actual realized capture fraction r and residual
  same-sign fast-weight ratio q in [0,1], change tag consumption from
  t*(1-r) to t*(1-r*(1-reserve*q)). No tag increase, new contact, queue
  reinsertion, new cue, extra attempt or time. Zero fast remainder,
  no actual transfer, exhausted debt, carried records all get no
  reserve. The immediate slow and fast weight updates are identical.
  Report actual reserved tag L1 versus normal capture and contact
  count; do not identify overlapping tags as episode-owned engrams.
* **Opportunity localization**: read-only per-cued native profiles
  at actual scans and each cycle boundary: mutable, tagged, tagged with
  nonzero fast weight, directional saturation, representable nonzero
  transfer, predicted L1. Separate missing tags, no fast weight,
  saturation and no representable transfer. Counts are record-local
  and may overlap; not unique synapses. Energy/cadence and actual
  attempts remain separate. Post-hoc free generation diagnostics label
  interior substitutions by actual native committed token, competing
  event vs shared token vs premature EOS, and correct prefix.

## Predeclared matched tests

Primary seeds cortex/SLL 19/20 (same as Wave57); 4 train cases from two
disjoint components, six independent protected cases. Compare closure
balance, closure contrast, episodic competition, each in independent
matched awake hold, previous specific, event-first, and event-first +
adaptive reserve waits. Three rounds of four 16-tick lessons, six
cycles of eight ticks per wait, so 1,152 additional physical ticks.
Replication changes cortex/SLL seeds to 29/30, with balance vs competition
and the same four waits (768 physical ticks). The base fixed probe and
all prompt-only diagnostic ticks are separately accounted and rolled
back. Same receipt namespace Wave57 is reused for this isolated
experiment; Wave58 reports carry additional metadata, not changed
Corpus admission semantics. Native curriculum, source digest, physical
budget, state rollback, cue audit, and protected-panel checks are
mandatory. Don't count eventless positions as errors with fabricated
scores. Known-case retention and absolute exactness are separate.

A small signed native synapse test independently verifies that tag
reserve leaves weights bit-identical to normal capture, preserves
only existing moved tags in the cue, and creates a measurable later
eligible opportunity without adding weights; no claim about recall
from this kernel test. Native multifamily CI results determine
effectiveness, not these contracts.

## Replication measurement (seeds 29/30)

Source [a4e350b](https://github.com/GitMaxer/lane1beta/commit/a4e350bd9abfeabdd76414d12926e21171c7ec00);
[native run](https://github.com/GitMaxer/lane1beta/actions/runs/52349114898),
[replication artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52349114898/artifacts/18073471433).
Passed native rollback, matched phase/physical budgets, queue and
capture audits and the separate signed synapse reserve/conservation
kernel test. Actual 768 comparison physical ticks + 148 base training
ticks + 8,384 speculative evaluation ticks; source restored.
Both credit policies had **zero** competing interior winners in 11
scored / 12 planned distinct teacher positions; no additional contrast
was activated, so the two credit arms are identical controls in this
fixture, not independent samples of an improvement. Exact per training
round 0,0,2/4; known 2/2 retained in every branch, all 12/24 repeated
train observations exact and all 36 protected observations non-exact
per branch (protected known denominator empty).

| Wait (each credit arm) | Attempts per cycle | Positive captures | Applied transfer L1 | Distinct events covered | Final positive queued cues | Exact /24 |
|---|---|---:|---:|---:|---:|---:|
| Awake | 0,0,0,0,0,0 | 0 | 0 | 0 | 78 | 12 |
| Specific | 2,2,2,2,1,0 | 9 | 0.31397170 | 4 | 0 | 12 |
| Event-first | 2,2,2,2,1,0 | 9 | 0.31397170 | 4 | 0 | 12 |
| Event-first + reserve | 2,2,2,2,2,2 | 12 | 0.55299879 | 4 | 66 | 12 |

Three positive reserve requests retained a measured 150.372061 L1
tag mass relative to standard local consumption across 470 contact
observations (not necessarily unique contacts). No energy holds.
Specific replay's 69 final queue records were 63 no representable
transfer and 6 no fast weight; event-first 64 and 5, respectively.
The reserve arm had 66/66 physically positive final cue previews.
This is a clear persistence effect within this fixture and budget,
not enhanced recall. All 12 incorrect interior observations per
branch were shared-token substitutions, not competing-event tokens.
Examples: `Agent.` and `Agent..` vs expected `Agent 1.` and
`Agent 3.`; both `Person 2.` and `Person 4.` were retained.

Final Specific record-summed profiles: 405,507 tagged contact
observations, 189 tagged/nonzero-fast, zero directional saturation,
zero representable positive transfer. Thus the observed exhausted
queue is not simply missing tags or energy; remaining tagged fast
mass is too small to produce a representable slow-weight change
under the existing capture rule (and some records have no fast
weight). Record-summed predicted L1 0 versus 0.01967347 with
reserve, not a unique-contacts mass or a promised future transfer.
Maximum immediate conservation error for reserve arm 1.86e-9.
Raw replication JSON SHA-256:
`3cc927d5efa0dbf720a52a2000bf2038380bc8065f4af8e9b401ea0552402364`.

## Primary measurement (seeds 19/20)

[Primary artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52349114898/artifacts/18072229383).
Passed native rollback, matched phase/physical budgets, queue and
capture audits and the separate signed reserve/conservation test.
Actual 1,152 comparison physical ticks + 142 base training ticks
+ 11,932 rolled-back diagnostic evaluation ticks. Initial 0/4 train,
0/6 protected exact. The balance-only candidate from the focused
Wave57 result does not transfer to the larger fixture: 1/4 exact
after training vs 3/4 for full Wave57 closure contrast.

| Credit | Exact by training round | Distinct teacher scored / planned | Correct distinct teacher | Competing winners | Extra interior contrast |
|---|---|---|---:|---:|---:|
| Closure balance | 0,0,1 | 11/12 | 0 | 0 | 0 |
| Closure contrast | 0,1,3 | 12/12 | 1 | 0 | 0 |
| Episodic competition | 0,0,1 | 11/12 | 0 | 0 | 0 |

Competition is an inactive intervention here, not an observed
improvement. Its measurements match balance exactly; omit duplicate
rows below rather than counting them as independent evidence.
Contrast used five additional boundary contrasts against premature
EOS, not new competing-event interior contrasts.

| Credit | Wait | Exact train per cycle (of 4) | Exact /24 | Final known retention | Positive captures per cycle | Actual transfer L1 | Final positive queued cues |
|---|---|---|---:|---:|---|---:|---:|
| Balance | Awake | 1,1,1,1,1,1 | 6 | 1/1 | 0,0,0,0,0,0 | 0 | 75 |
| Balance | Specific | 1,1,1,1,1,1 | 6 | 1/1 | 2,2,2,1,0,0 | 0.28112053 | 0 |
| Balance | Event-first | 1,1,1,1,1,1 | 6 | 1/1 | 2,2,2,1,0,0 | 0.28112053 | 0 |
| Balance | Reserve | 1,1,1,1,1,1 | 6 | 1/1 | 2,2,2,2,2,1 | 0.52379633 | 0 |
| Contrast | Awake | 2,3,2,2,2,2 | 13 | 2/3 | 0,0,0,0,0,0 | 0 | 78 |
| Contrast | Specific | 2,3,3,2,2,2 | 14 | 2/3 | 2,2,2,2,0,0 | 0.28553701 | 0 |
| Contrast | Event-first | 2,3,3,2,2,2 | 14 | 2/3 | 2,2,2,2,0,0 | 0.28553701 | 0 |
| Contrast | Reserve | 2,3,3,2,2,2 | 14 | 2/3 | 2,2,2,2,2,2 | 0.52371852 | 0 |

Both reserve arms recorded three requests with positive actual tag
reserve, maximum fraction 0.5. Balance: 143.111372 L1 tag mass
across 432 contact observations; contrast: 177.519321 across 521.
Specific/event-first covered all four distinct events already,
so event-first has no demonstrated recall or coverage advantage here.
Reserve extended positive captures through cycle six (11 vs 7,
12 vs 8), but final positive cue preview was zero in the primary
fixture, rather than the replication's 66. Final depleted queue
records had no representable transfer, 64 of 64 balance reserve,
66 of 66 contrast reserve. No energy holds. Same clock budget;
larger cumulative transfer is a measured intervention, not
matched transfer mass. Across both seeds, no reserve arm improved
exact responses versus its own specific or event-first control.
No protected recall was exact (36 repeated observations per wait
arm, 0 initially known). Protected retention undefined; no proof of
generalization or established-memory protection.

Interior post-hoc diagnostics: all non-correct distinct observations
were substitutions of common token (period), not another trained
episode's distinct token. Balance: 18/24 shared substitutions and
6/24 correct for all four waits. Contrast: 10/24 shared substitutions
and 14/24 correct in all three sleep waits (11/24 and 13/24 awake).
Example final contrast reserve answers: `Agent.` vs `Agent 1.`,
`Person 2.` correct, `Agent..` vs `Agent 3.`, `Person 4.` correct.
Native sequence availability and actual exact status remain separate
from position-level observed diagnostics.

## Conclusion / next prospective gate

Adaptive reserve causally extends useful replay opportunity and
physical capture in both initializations, not durable recall or
capacity. Event-first ordering is a valid, opt-in scheduler, but the
previous specificity already covers all four episode distinctions.
No new competing-winner credit was consumed in either native fixture;
a deliberate independent contrast corpus with true alternate-event
errors is needed before claiming efficacy. For this fixture the
strong evidence points to common-token attraction and/or native
interior context retrieval rather than cross-event ID substitutions.
Retain Wave57 contrast as the wider acquisition control; test
shared-token competition at weak distinct positions (including
correct-but-low-margin), prefix-conditioned endogenous retrieval,
and representable residual-fast transfer under fixed tick AND
transfer-mass controls. Evaluate on new seeds and known protected
cases; fixed tiny synthetic codec and shortened native cycles are
not a proof of long-term organism-scale memory. No default policy,
release or checkpoint promotion.

Final Specific primary record-summed profiles: balance 401,229
tagged contact observations / 127 tagged with nonzero fast weight;
contrast 409,938 / 268. No directional saturation and no representable
transfer in either. Reserve final profiles likewise zero representable
transfer despite 182 and 252 tagged/nonzero-fast observations.
Immediate conservation error maximum 0 for primary captures.
Raw primary JSON SHA-256:
`2d5ac401db8aca87357fc4e4490f7debace79f92482f8a452265aaa7a9b49646`.
