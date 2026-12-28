# Wave59 — Shared-Token Interference & Contextual Memory Reinstatement

2026-12-28 — research only. Wave58 found the additional other-event-token
credit inactive on both initializations, while shared-token substitutions
at distinct interior positions dominated errors. Adaptive reserve increased
positive capture opportunities without demonstrating better exact retention.

## Predeclared experimental protocol

* Three teacher policies: Wave57 full closure contrast; shared suppression;
  suppression plus weak distinct margin recovery. Track errors only after
  consuming a scored native teacher receipt. Reduce gain only on a correct
  structurally shared target with prior success and prior observed interference
  by that token on a distinct interior position (margin >= .15). Scale by
  1-.5*min(1, count/2) with .25 native floor. Preserve weak/wrong closure, EOS
  and existing contrast exactly. The joint arm also restores weak *correct*
  distinct interior gain to at least .85+.15*(.15-margin)/.15 after prior
  shared interference. Max native gain; not an inference score override.
* Read-first contextual reinstatement: at positions >0 require a unique
  resolved native CA3 pole, resonance >= .985 and exact equality of the
  emitted prefix to the stored trace prefix. Blend its unit vector at
  .35*clamped resonance into the existing apical context, retaining its
  original norm. No future-token lookup, no expected response input, no
  logit path, no new event, no extra tick. Passive observation and equally
  gated live syntax-query vector blend are independent read-only controls.
  Measure actual input/score hashes on comparable prefixes, exact recall,
  cue norm, eligibility, query/pole cosine, and executed clocks. A similar
  query/pole is not evidence for stored-memory-specific recovery.
* Native mass-bounded replay: fresh specific and persistent each get the
  same predeclared cumulative .20 actual slow-weight transfer L1, chosen
  below the prior Wave58 observed transfer scale, not fitted on held-out
  outcomes. Immediately before capture, preview native clamped/rounded
  transfer and if necessary bisect capture fraction within [0, configured
  fraction]. Reconcile actual writes with preview and stop admissions when
  remaining <= 1e-6. Preserve energy/cadence, physical waits, queue provenance,
  audit and default behavior. Match only if both branches actually reach
  the cap within 1e-6 and differ by <= 1e-6. A cap is not guaranteed matching.
* Two independent native seeded tiny fixtures (19/20 and 29/30), four TRAIN
  cases from two families and six protected cases from disjoint families,
  learned source rollback, 3 x 4 full 16-tick lessons per teacher arm.
  Three matched physical wait modes (awake, specific, persistent), six
  8-tick cycles each. Primary compares all three teacher arms; replication
  compares closure contrast vs joint margin policy. Independent prompt-only
  contextual controls at the trained anchor. Report exact closure, interior
  substitutions, actual scored credit, positive transfers and protected status.
  Small fixture, not statistical generalization or a default policy candidate.
  No protected fit, checkpoint promotion or deployment.

## Verification

Source commit: [52269e1](https://github.com/GitMaxer/lane1beta/commit/52269e131edf704deea8ebb8321a9116297fb0d1).
[Native CI run 52354223115](https://github.com/GitMaxer/lane1beta/actions/runs/52354223115):
both jobs passed, including 24 kernel/contracts plus one full native
experiment per seed. All 131 locally executable pure tests and compilation
passed; Python syntax and the re-triggered Wave58 native CI passed.
Full repository Tests was still running when this report was prepared.
Actual native artifact ZIPs (downloaded and SHA256-verified):
[primary](https://github.com/GitMaxer/lane1beta/actions/runs/52354223115/artifacts/18074468705)
(f54f30d45557b60dee8411d8eed887d12db1ddff3a6ee7f1c8a83d3a8f0adb93),
[replication](https://github.com/GitMaxer/lane1beta/actions/runs/52354223115/artifacts/18074996861)
(786d40cae218cdf76c346164ff7d2c859b4263f8b65747edac987180c1fad668).

## Measured native results

Same source restored on both fixtures; 1,008/672 matched additional
physical ticks and 9,900/7,540 executed evaluation ticks respectively.
The denominator for repeated observations is four trained cases x six
cycles; these are **not independent examples**.

| Seed | Teacher | Exact after 3 rounds /4 | Awake exact /24 | Specific exact /24 | Persistent exact /24 | Actual shared damping | Weak distinct restorations |
|---|---|---:|---:|---:|---:|---:|---:|
| 19/20 | closure contrast | 3 | 13 | 13 | 13 | 0 | 0 |
| 19/20 | shared suppression | 3 | 12 | 13 | 13 | 4 | 0 |
| 19/20 | shared margin | 3 | 12 | 13 | 13 | 4 | 0 |
| 29/30 | closure contrast | 2 | 10 | 10 | 10 | 0 | 0 |
| 29/30 | shared margin | 2 | 10 | 10 | 10 | 1 | 0 |

All protected panels started with 0/6 correct and remained at 0/6; known
protected retention is undefined, not demonstrated. Distinct scored
positions: primary 12, 1 correct and 7 shared-token misses, all policies;
replication 11, 0 correct and 6 shared-token misses. Mean native margin
primary -0.791354 to -0.786993; replication -1.047925 to -1.047654.
Actual strong shared damping reduced four primary gain factors
(0.274–0.311) and one replication factor (0.267) to 0.25, but there
was no improvement in exact recall. Joint margin rescue never activated.

### Context reinstatement: mechanistic effect, no memory-specific effect

At the matched post-training anchor each primary arm applied the blend on
10 positions; each replication arm on 8. Respectively 10/8 input hashes
and 11/12 raw score hashes changed versus the passive baseline. Onsets
all matched; no extra executed ticks in the context arms. But mean
live-query/pole cosine was exactly 1.0 in all five teacher conditions,
and the stored-pole intervention matched its live-query control's input
**and score fingerprints on every comparable ledger** (152/152).
Exact train recall was unchanged (3/4 and 2/4), as was protected recall.
This fixture provides no distinct stored-pole signal beyond the query.

### Replay: actual quantitative match, no superiority at that budget

| Seed | Teacher | Specific actual L1 | Persistent actual L1 | Absolute difference |
|---|---|---:|---:|---:|
| 19/20 | closure contrast | 0.199999998324 | 0.199999999255 | 9.31e-10 |
| 19/20 | shared suppression | 0.199999986216 | 0.199999989942 | 3.73e-9 |
| 19/20 | shared margin | 0.199999986216 | 0.199999989942 | 3.73e-9 |
| 29/30 | closure contrast | 0.199999998324 | 0.199999997392 | 9.31e-10 |
| 29/30 | shared margin | 0.199999997858 | 0.199999993201 | 4.66e-9 |

All five pairs reached the cap with tolerance 1e-6 and passed audit.
Every capped branch used just two positive transfers, one fresh distinct
event; persistence reserved tags on the first, but both policies exhausted
their allowance at adjacent ticks (335/336 or 341/342). No improvement in
exact recall versus the other capped policy. The cap was spent early; this
does **not** test pacing or fair coverage across the full six cycles.

## Decision and next research question

Do not promote any Wave59 policy. The causal control is informative:
the stored CA3 pole and live query are redundant in this tiny fixture,
and overconfident shared closure remains difficult to distinguish from
interior emission despite bounded gain suppression. Next, test nonredundant
episode-context residuals of stored *past* native activity against the live
query and previous-token cue, with a zero-residual abstention control and
no next-token or held-out information. Independently pace the same .20 L1
budget across cycles with explicit per-event diversity, rather than spending
the entire mass at the beginning. Keep the mass-matched, passive, and
live-query controls. The experimental constants and fixture are engineering
choices, not empirically optimized general parameters.
