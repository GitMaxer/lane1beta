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
