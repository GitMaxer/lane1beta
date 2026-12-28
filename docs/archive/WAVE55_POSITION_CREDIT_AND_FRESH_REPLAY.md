# Wave55 — Position-Aware Credit & Fresh Memory Replay

2026-12-28 — research branch; diagnostic only. No automatic release or checkpoint mutation.

## Motivation and hypotheses

Wave54.1 measured 23/24 scored full-sequence presentations with costed
calcium stabilization, but free generation still emitted a shared period
and EOS rather than the learned onset. All 24 measured sleep replay
attempts removed carried records, not the current Wave54 presentations.
These are distinct failures: credit distribution and replay competition.
A scored teacher receipt is not successful free generation.

## Position-aware native SLL credit

Two matched full-sequence arms use the same read-first role-address /
theta preparation, all native local cortical windows, native SLL CE and
the Wave54.1 costed calcium feedback. No extra updates or query inputs.
The baseline observes position receipts without changing gain. The
experimental controller maintains distinct onset, continuation and EOS
pre-update native NLL and wrong-prediction EMAs (0.25 new sample weight),
plus scored presentation counts per target. Eventless/unscored targets
supply neither an artificial zero loss nor a count. After all three
classes have actual scores, the difficulty factor is the mean of the
class's NLL and error ratios to the maximum observed class, clamped
to [0.5, 1]; recurrence factor is sqrt((1+least recorded target count)/
(1+target count)), clamped to [0.5, 1]. Missing/zero denominators give
neutral evidence. Gain is native gain times both factors, in [0.25, 1]
of that native ceiling. Cold start is identical. The scope never modifies
decoder scores or free generation, and uses no protected targets.
The controller is an engineering hypothesis, not a biological claim.

## Fresh replay

Fresh means an actual scored row newly admitted during this experiment:
unique presentation ID and native admission tick, matched to teacher
receipts and pinned at the trained anchor. Untagged older rows are
carried; their absolute admission age is unknown. Every sleep arm starts
from the same trained before-image. Both qualified priority and fresh
balanced use the same native positive-transfer preview, actual qualified
capture, audit, NREM cadence and paired-zone release floor. When both
cohorts qualify, fresh balanced prioritizes the cohort with fewer
**actual positive** captures across the two cycles (fresh on tie).
Within each cohort it preserves original priority order. If preferred
rows cannot capture, it falls back to native qualified candidates from
the other cohort. No queue edits outside native admission/capture; no
duplicate replay, synthetic tags, priority mutation, artificial slow
weights, quota on a miss, or extra sleep ticks. Energy hold consumes no
scan cadence. Actual selected rows, ages, predicted/actual L1 and
conservation audit are recorded; overlap of a cue with tagged synapses
does not establish an episode-specific engram.

## Protocol and gates

Fixed learned anchor, two training arms each with three rounds of two
lessons. For each trained arm, matched awake hold, qualified priority and
fresh balanced sleep (two 8-tick natural cycles, no forced wake).
All prompt-only evaluations are rollback transactions, including
protected cases; any incomplete sleep is reported without forcing recall.
The entire source is restored. Native JSON includes both teacher-score
and committed prefix/EOS/retention evidence, cohort removal reconciliation,
physical clock, energy admissions and replay audits.
 
Local policy contracts and pure Waves41–55 regression: **109 passed**.
Native tiny fixture passed separately; remaining CPU CI gates were still
running when these measurements were recorded.

Implementation: `ziwago/organism/position_credit.py`,
`ziwago/scco/fresh_replay.py`, `tools/probes/position_credit_replay.py`,
`ziwago/organism/integrated.py`; test and report in the Wave55 Actions step.
Existing default policies stay unchanged.


## Native measurements (source commit 2d70ab8)

[CI run #555](https://github.com/GitMaxer/lane1beta/actions/runs/52300111030),
[JSON artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52300111030/artifacts/18052695845).
The Wave55 native gate and artifact upload succeeded. The experiment
restored both its learned and initial source hashes. Real training/wait
ticks: 288 for Wave55 (192 matched lesson ticks + 96 matched wait ticks),
plus 72 base training ticks; 1,120 executed evaluation ticks. Eight
natural sleep cycles each had 2 NREM, 2 REM and 4 awake ticks; four
awake controls each had 8 awake ticks and no replay.

| Teacher evidence | Native | Position-aware |
|---|---:|---:|
| Scored/all opportunities | 23/24 | 23/24 |
| Onset predicted correctly | 0/6 | 0/6 |
| Continuation predicted correctly | 4/12 | 5/12 |
| EOS predicted correctly | 6/6 | 6/6 |
| Summed onset gain | 9.89958 | 9.87801 |
| Summed continuation gain | 20.04957 | 15.76283 |
| Summed EOS gain | 10.14734 | 5.19810 |
| Calcium pump ticks | 48 | 48 |
| Summed pump load | 38.60729 | 38.60729 |

The position-aware factors ranged approximately 0.987–1 onset,
0.467–1 continuation and 0.354–1 EOS. Correct teacher predictions are
pre-update native argmax, not prompt-only recall. Onset NLL decreased
from 2.5730 to 2.5243; EOS NLL rose from 1.5472 to 1.7628 but its
teacher argmax stayed correct for all six presentations.

| Prompt-only, correct first token / 2 trained cases | Native | Position-aware |
|---|---:|---:|
| After round 1 | 0/2 | 0/2 |
| After round 2 | 0/2 | 0/2 |
| After round 3 | 0/2 | 1/2 |
| Awake hold cycle 1 / 2 | 0/2, 0/2 | 2/2, 1/2 |
| Qualified priority sleep cycle 1 / 2 | 0/2, 0/2 | 2/2, 1/2 |
| Fresh balanced sleep cycle 1 / 2 | 0/2, 0/2 | 2/2, 1/2 |

The position-aware third-round responses were punctuation repetitions
and Person..; after the first wait they were Agent.. and Person..
in all three wait branches. At the second wait the first onset was
again incorrect. Exact prompt-only response accuracy remained 0/2 in
every arm and protected cases were 0/2 at baseline and throughout.
The exact-recall retention denominator is zero. No fresh-replay-specific
behavioral improvement is established; transient recall onset improvement
also occurred with awake hold.

| Training / replay policy | Positive fresh / carried | Actual transfer L1 | Fresh-row transfer L1 |
|---|---:|---:|---:|
| Native / qualified priority | 0 / 4 | 0.04754012 | 0 |
| Native / fresh balanced | 2 / 2 | 0.04754012 | 0.03374653 |
| Position-aware / qualified priority | 0 / 4 | 0.01133526 | 0 |
| Position-aware / fresh balanced | 2 / 2 | 0.01133526 | 0.00773974 |

There were 23 admitted fresh rows in each trained queue. Qualified
priority removed only carried rows. Fresh balanced removed two fresh and
two carried rows in each arm, with fresh admission ages of 85 and 79
physical ticks (one continuation and one onset). All 16 actual capture
attempts had positive physical transfer and exact queue-removal
reconciliation. Every audit had zero changes outside the cue, zero
tag consumption without transfer, and zero maximum sum error. Minimum
paired-zone release was 0.752696 (floor 0.2); no extra sleep or scan
opportunities were added. Total capture mass was essentially identical
within each trained arm; it was substantially lower in the position-aware
than native-credit arm. These different training states are not evidence
of a replay efficiency improvement. Cue overlap remains insufficient to
attribute individual weights to the episode.

Outcome: **native fresh cohort access confirmed; partial onset
improvement; full sequence and persistent retention not demonstrated.**
Keep both mechanisms experimental and default-off. Next useful question:
whether repetition-specific continuation credit and position-aware
capture inside the fresh cohort improve committed prefixes without
sacrificing native EOS, transfer mass or physiology. A wider held-out
panel and longer matched waits are required before promotion.
