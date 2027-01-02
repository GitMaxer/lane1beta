# G103 — one source-current contrastive proof, pooled explicit rankings
G102 requalifies its 72 explicit paired support frames before each ranking. G103 performs one support requalification per bounded batch and coalesces exact current canonical query/candidate packets only within the call. Per-plan exact numeric rankings, source proofs, logical counters and candidate identities unchanged; aggregate actual HKB counters separately measured. Whole batch rejects stale model or mid-call mutation; no persistent source cache. 
9 controlled actual HKB panels (3 seeds ×2/4/8 facets, full directed score), 2/4/8 queries alternating serial/batch three repeats. 378/378 exact ranked outputs (126 per repeat). Actual support, query and repeated target inventory charges below are per-repeat panel totals, not multiplied by timing repeats.

| Queries | Serial / pooled HKB reads | Serial / pooled bytes | Aggregate CPU speedup |
|---:|---:|---:|---:|
|2|1,386 / 702|2,225,614 / 1,127,428|2.03x|
|4|2,772 / 720|4,451,246 / 1,156,688|2.26x|
|8|5,544 / 792|8,905,008 / 1,274,650|3.30x|

27/27 faster. Exact cold, stale-source, read cap and late mutation checks passed. This is measured detached current source reading and task geometry requalification, not end-to-end organism throughput or native skill. Reproduce `python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_batch_current_contrastive`.
