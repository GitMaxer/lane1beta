# R29 — prove irreducible missing-cell ambiguity, not a missing fact

On the frozen R28 independent CAL policy, compare no witness, initial-only
and every-four-actions witness. Source/model/cell refinements are untouched
until a constructive proof excludes a universally robust strict winner.
The witness tests each candidate against a competitor in a legal possible
missing world uniformly over current known cells and shared model radius.
See the proof document. It cannot say which actual point or winner exists.
The product-simplex uncertainty assumption is explicit; dependencies across
missing facets/candidates are not modelled.

## Locked actor-held WISDM descriptor replay, 12 panels / 72 queries

Prior held set reused (not fresh learning evidence). Every arm used same
source inventory, exact FIT/SEL model, coarse d3/r8 selected on independent
CAL, and equal cap. Counts below out of 72; mean wire bytes and online
process CPU milliseconds include the whole policy and failed proof attempts.

| Missing scenario/cap | Baseline strict | Exact direct robust | Initial proof | Periodic4 proof | Wire baseline → initial / periodic | CPU baseline → initial / periodic |
|---|---:|---:|---:|---:|---:|---:|
| Full /4 |37|72|0|0|617.8 →617.8 /617.8|83.2→79.1 /78.9|
| Full /8 |72|72|0|0|612.1→612.1 /612.1|74.2→80.2 /86.5|
| Single /4 |33|53|0|6|646.0→646.0 /629.8|87.7→112.8 /152.1|
| Single /8 |53|53|0|14|729.1→729.1 /642.2|118.0→138.5 /158.3|
| All one /4 |0|0|48|71|857.2→568.4 /465.2|148.7→81.6 /62.4|
| All one /8 |0|0|48|71|1485.8→767.9 /468.6|409.6→171.0 /75.3|
| All two /4 |0|0|71|72|924.8→419.2 /413.0|186.7→50.7 /44.6|
| All two /8 |0|0|71|72|1568.3→428.2 /413.0|481.2→51.1 /43.3|

All ordinary strict-certificate counts exactly preserved. Full observation
skips all witness evaluations, exact actions/wire/gaps preserved. On
failed attempts original schedule/actions/wire exact. No proof where
direct robust oracle has a strict winner. 36/36 whole unavailable controls
refused without witness. Across 1,728 runs: 266,112 score/gap +22,464
coefficient radius checks; 6,484 constructive pair validations using
actual observed known coordinates and synthetic missing vertices only,
no false certificate. Smallest strictly certified gap 0.0062603.
Actual fully observed numeric winner used independently for bound audit,
never to construct or validate the witness. 111/111 reading tests pass.

At cap8 all-one periodic saves 68.5% wire, 81.6% measured CPU; all-two
periodic saves 73.7% wire, 91.0% CPU. Model reads 425→271.4 /269.0 B;
source logical cell bits 1130.6→394.6 /1144→286.9. Mean witness-only CPU
45.4/28.9ms and logical local synthetic numeric traffic 18,015/11,378 B;
not source traffic. Single-missing cap8 periodic saves 11.9% wire but
adds 34.2% CPU, and initial gives no proof, so **no default**. Full
observed timings reflect independent measured runs; no extra witness
calls. Direct fully observed scoring is far faster when all actual points
are already available; this is a detached uncertainty/transport policy.

No HKB, C/ZAP, decoder, semantic/native, source-fact or execution
authority. Prefer explicit missing-heavy workload only; do not treat
unresolved ambiguous cases as an inferred fact. R30 follows separately
to avoid computing unused same-side pair matrices.

Reproduction: pinned WISDM descriptor manifest + exact R28 CAL results
and selection, run benchmark_missing_ambiguity then summarize_missing_ambiguity.
