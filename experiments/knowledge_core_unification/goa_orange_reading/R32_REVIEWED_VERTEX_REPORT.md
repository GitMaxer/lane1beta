# R32 — exact reviewed immutable current prefix geometry reuse

R31 profiling identified repeated stock TriangleEnvelope construction
as dominant, not remaining pair arithmetic. R32 validates all typed
immutable current prefix depths/codes against explicit current pins,
reconstructs canonical dyadic vertices/offset/scales in one vectorized
batch and requires bit-identical immutable materialized stock arrays.
Malformed/mutable/altered readonly geometry, mismatched prefix or
missing observed facet, invalid code, changed logical bits and tampered
synthetic packet digest are refused. Then copy reviewed known geometry,
replace only missing facets with analytic depth16 repeated-corner
dyadic templates, pack exact GT1 synthetic bytes, and run identical
stock center bound/coordinate arithmetic on that reviewed array.
No producer/source reads; no changed R31 gates, proof pairs or scores.

**Microbenchmark** exact synthetic generation + fast bounds + coordinate
boxes, seven paired repetitions, tracked scratch (not process RSS):
| n | stock→reviewed CPU ms | stock→reviewed tracked peak B |
|---:|---:|---:|
|2|7.18→1.57|41084→33210|
|8|15.87→2.48|132160→101366|
|16|33.11→8.55|257712→196778|
|32|43.53→5.38|508192→380602|
|64|102.67→11.46|988182→733132|
|128|157.84→15.78|1924960→1414506|

189,000 exact micro vertex +14,000 center score checks. Additional
random/corner/deep/zero mixed scalar/vectorized tests n2–128, explicit
tamper refusals, exact stock synthetic wire and coordinate box parity.
120/120 reading tests pass.

**Locked actual actor-held WISDM**, same prior R29–R31 masks and
FIT/SEL model, R28 CAL selection. 1,728 matched complete exact result
digests (3,456 runs), bit-identical proof pairs/lower floats, gate
counts, ordinary bounds/stop/actions and actual source/model/wire.
532,224 score/gap +44,928 radius checks, 12,968 explicit constructive
pair validations; no false proof, 72 unavailable controls skipped,
full observation skips all geometry work. No held selection.

| cap8 variant | schedule | proof /72 | geometry setup CPU ms stock→reuse | all witness CPU ms | online CPU ms |
|---|---|---:|---:|---:|---:|
|single missing|initial|0|12.0→2.9|14.6→4.7|165.8→131.9|
|single missing|periodic4|14|61.0→12.0|71.4→21.2|180.9→119.1|
|all one|initial|48|24.4→2.9|29.9→6.3|188.6→174.9|
|all one|periodic4|71|37.3→5.3|42.9→10.1|73.2→55.0|
|all two|initial|71|24.3→3.7|27.7→7.4|49.4→28.5|
|all two|periodic4|72|29.8→3.6|33.5→7.0|47.1→24.8|

All cap8 periodic setup improved in 71–72/72 matched runs, cap4
71–72/72. Failed single-missing attempts remain explicit overhead;
R32 reduces them, does not claim semantic/native learning. At single
cap8 periodic, 62,214→147,387 explicit accumulated allocated geometry
array bytes incl 63,037 review bytes (separate logical allocation
accounting, not peak or actual HKB/source wire). Added review work
is justified by exact validation; isolated tracked peak decreases
because fewer per-row object/work allocations. Local R29 numeric
metadata and actual source/model command wire unchanged.

Prefer only this reviewed kernel inside explicit R31 research path
when its exact current prefix contract holds; **no default**. Detached
product-simplex uncertainty only, no missing-point inference,
HKB/C/ZAP/native/decoder/fact authority. Reproduce benchmark_reviewed_vertices
with pinned source shards then summarize_reviewed_vertices.
