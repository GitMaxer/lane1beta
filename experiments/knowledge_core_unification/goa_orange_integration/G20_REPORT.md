# G20 – exact shared direct target reading

G19 revealed that partial overlap acquisition is slower than complete direct
reading when all current source checks are charged. G20 improves the strong
direct baseline itself: a bounded explicit multi-query target read batches
unique canonical packets under one caller-serialized HKB read, reconstructs
each individual frame without blending role evidence, and ranks observed
geometry. Query staleness and wrong-anchor refusal remain local. Per-result
lineage is identical to serial; aggregate reads are charged once, not hidden
as a persistent cache. No map fit or projection is used for direct ranking.

54 controlled panels, 3 independent seeds, rectangular 6→4/4→6/8→12
charts, 12/48 candidates, 3/6/12 queries. **11,340/11,340** exact ranked
rows including source pins and typed roles. Actual HKB calls 11,718→1,998
(5.86× fewer); median CPU speed 2.25× (range .58–5.21×; not universal).
No HKB mutation. One stale query refused while unrelated queries remained
current; valid packets deliberately swapped across expected anchors refused
exactly as serial. Strong comparator for future uncertain acquisition.
No graph expansion, no native or semantic claim.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_direct_target_batch
