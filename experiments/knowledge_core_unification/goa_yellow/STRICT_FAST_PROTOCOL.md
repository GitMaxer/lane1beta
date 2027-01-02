# GY21 no-law strict_path cold facade protocol

Compare original GY21 fast_menu fallback, dependency-extracted opt-in
fast_menu, original direct path_read and modified direct path_read.
All use untouched original U16 chess Map and original conflict revision
with exact no-law typed query, caller owner and cap100000. Actual direct
wrapper returns PathRead; facade compares its result, not claim entire
facade response equivalent to direct API. Scenarios import-only and first
actual observed, unknown, conflict query. Preload authorized HKB and build
world before timer; import modules, build actual Query/RelationIntent
outside query timer. First query time includes any lazy dependency load.
No serialization before module profile; canonical result summary after.
12 fresh child processes per arm/scenario, randomized order per repeat,
one untimed child warmup per arm/scenario. Same interpreter/environment,
no reuse across children. Report median and min/max times, process maxRSS,
module closure counts (GOA and total). No algorithmic improvement claim;
same exact logical work/result/status. Direct original already strong
lower-overhead baseline. No graph/operator/learner/native module load in
ordinary patched explicit strict path; full fallback unchanged. Pickling
legacy paths explicitly may load old modules. No user system changes,
no HKB writes, no physical ticks. Benchmark CPU wall times local cloud
only, no general hardware speed or ATP claim.
