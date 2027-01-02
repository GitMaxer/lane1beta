# GY21 opt-in lawless strict-path fast facade dependency extraction

Base published exactly GOA-yellow 9bfb4f5b59766ea1af9d54e620778a4418951498,
tree d7cbd9c6f9b2491e4521a79979daf8f0385bdf7f. Scratch patch
STRICT_FAST_GY21.patch (sha256 a85198fe433ae581315f1502350c1d13af2f18aa080cd5df9130540558a0c265),
git apply --check passes against clean actual base. No root checkout,
runtime, geometry, HKB, native or default changes. Exact base/patch module
SHA256 inventory STRICT_FAST_SOURCE_PINS.json.

## Why this is an import-only improvement

Original explicit fast_menu handles HKB-visible/observation-only requests,
but lawless strict RelationIntent fell through to full cognitive_menu
despite actual read_path only using one bounded current FAST slot. Simply
lazy-importing original path_read still loads adaptive_routing, pipeline
and pipeline_pooled. Extract only existing Mode and Stage and exact
pooled_stage/_pooled/_limit into lightweight routing_mode and
pooled_stage_core. Original adaptive_routing, pipeline, pipeline_pooled
and path_read expose the exact same aliases. Mode.__module__ remains
goa_yellow.adaptive_routing and Stage.__module__ remains goa_yellow.pipeline;
legacy pooled_stage/_pooled/_limit callable module aliases preserved.
Same in-process type identity, old pickle names and new pickle roundtrip.
Explicit pickling may load legacy modules, not normal read.

No algorithm changes: normalized Python ASTs of _pooled, pooled_stage,
_limit, read_pooled, read, read_path exactly equal original. Full pipeline
still imports its existing adaptive definitions and behaves same. Path
module imports light exact single-stage implementation only, and the
existing path-extraction/verification modules (no compatibility graph or
learning). New opt-in facade recognizes only caller explicit strict_path
with actual empty tuple laws, passes same stale/resource/mode/budget
validation, same navigation error and same original read_path arguments
(audit_laws unchanged, independent_plan=True). Existing strict-path
binding behavior intentionally unchanged: raw hkb_binding not required
or used by this legacy typed slot API, no new upstream actual HKB support
authority. Invalid list-law menu/nonempty tuple and other intents fall
back unchanged full menu. No extra logical work, route/model, graph
builder/search, native action or semantic claim.

## Exact parity

Fresh cross-process canonical complete nested public results and exception
type/message: 2454/2454 against original GY21 fast facade, actual original
U16 chess current scopes A/B/V/absent and original functional conflict
revision, filtered by queried object, missing/ill-typed subject/role/
object, synthetic actual typed nonfunctional rows0/1/2/20/40 and duplicate
source receipts, all budget caps0..100000, both audit flags, valid/zero/
invalid/stale/foreign resource hints, absent/forged/object binding, stale
generation, navigation error, invalid audit/build/budget and unchanged
nonempty/invalid-law fallback. Status inventory fact280, unknown200,
hypothesis96, refused300, unresolved1404, exceptions173 and derived1 in
explicit nonempty fallback. Direct PathRead exact same nested result and
work checked for every applicable result. Canonical result hash
3de7a71196af6b310628d965f2b455dfe118459cc218345fb9f03e09d303677d,
STRICT_FAST_PARITY.json. No suppressed exception.

Additional fresh full old/new pipeline and pooled stage comparison
600/600 exact nested result/view parity for actual scopes/conflict,
all four Modes, audit boolean, caps0..1024. ASTs identical as above;
STRICT_FAST_STAGE_PARITY.json canonical hash
cd799b3112271fcc4000d4b2c3257b90485eabf68bd063d7a8e3e04b0d40b031.
Targeted unittest55/55 (original adaptive, pipeline, pooled allocation,
path, cognitive menu, prior fast facade + new exact alias/pickle/closure
tests; no pytest installed in this standalone Python env).
No learned or native action. HKB exact actual source not vendored.

## Fresh-process cold measurement

Locked STRICT_FAST_PROTOCOL.md; 12 fresh children per arm/scenario,
random order, same actual original U16 fixture; pre-load HKB/build Map
before timer; time module import and first call separately (lazy loads
inside call). Same exact actual statuses+logical work: observed fact22,
unknown16, conflict refusal26. All four arms agree. Median local wall
milliseconds import+first query (not solver speed):

| arm | observed | unknown | conflict | GOA modules after query | final maxRSS observed KiB |
|---|---:|---:|---:|---:|---:|
| GY21 fast fallback |186.509|186.480|197.776|92|39116|
| patched fast |27.282|26.444|27.435|16|30788|
| GY21 direct path_read |20.330|20.598|20.497|11|30532|
| patched direct path_read |16.530|15.427|16.630|9|30276|

Patched fast avoids full fallback ~6.8–7.2× colder end-to-end in these
local fresh processes; existing direct path_read already cheaper than
facade (patched direct even lighter). Fast import-only unchanged module
closure10, median23.168→24.908 ms (noise; not a claim of improvement).
Original observed first-call163.542ms→6.089ms with imports included.
Patched ordinary explicit strict path final GOA modules16: package,
cognitive_types, extraction, fact_dispatch, fast_menu, hkb_direct,
law_catalog, linear_path_extraction, path_extraction, path_plan_verify,
path_read, pooled_stage_core, proofs, qualified_fact_read, resource_math,
routing_mode. No adaptive_routing, pipeline, pipeline_pooled,
cognitive_menu, compatibility graph arsenal, recursive/nested solver
or native/stock imports. Direct patched closure9.
Observed full process maxRSS median8,328 KiB lower, not model memory
or run-time energy. Total newly loaded Python modules95→17; direct12→10.
No claim of hot-path algorithm or logical cost savings. Raw 192 records
STRICT_FAST_BENCHMARK.json, protocol source and benchmark in same scratch.
Recommend integrate narrow facade opt-in + dependency extraction only,
run full branch suite/CI and regenerate packaging closure profile against
new exact commit. No ordinary full menu behavior or defaults changed.

Root integration against exact published GY21 9bfb4f5b tree d7cbd9c6f9b2491e4521a79979daf8f0385bdf7f: 2454 full public result/exception cases +600 pipeline/stage results reproduce the same canonical SHA256 and all status counts; six normalized function ASTs unchanged. Integrated source-pin metadata separate. Explicit GOA_STRICT_BASE, GOA_STRICT_FAST, GOA_U16_REFERENCE paths and optional GOA_STRICT_RESULT for reproduction; no hardwired machine paths. Root fresh interleaved observed/unknown/conflict import + first query old199.619/201.234/230.715ms → patched29.577/27.056/28.162ms, GOA modules92→16, actual work unchanged. Strong actual direct path still cheaper patched20.062/15.327/17.656ms and9 modules. RSS high-water descriptive (visible old39348KiB→31036KiB). Timing variance/concurrent validation; not a new task-accuracy or physical claim. Root 54 targeted tests11 subtests green, actual native/resource/ABI quote changed target31 tests68 subtests.
