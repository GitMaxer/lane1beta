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
Native tiny fixture and all CPU CI gates must be evaluated separately.
Until actual native measurements confirm it, improved sequence accuracy,
retention and cohort coverage are hypotheses, not claimed outcomes.

Implementation: `ziwago/organism/position_credit.py`,
`ziwago/scco/fresh_replay.py`, `tools/probes/position_credit_replay.py`,
`ziwago/organism/integrated.py`; test and report in the Wave55 Actions step.
Existing default policies stay unchanged.
