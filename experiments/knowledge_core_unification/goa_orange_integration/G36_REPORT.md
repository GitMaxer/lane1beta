# G36 – exact shared source reads for context overlap product

Optional same-atlas grouping of explicitly active factor queries, then
G34/G35 projection batch. Only factors with identical live atlas object
share a read; each map independently validates exact current support and
candidate scope; common source is not independent evidence. Canonical
query records are deduplicated only in this call. Separate factor and
shared phase counters account for every actual read, including zero-share
factors skipped. No cross-call fact or permission cache.

12 actual controlled HKB panels, 288/288 exact G33 result rows, typed
lineage/candidate scope and conditional overlap scores. Shared target
support 870→684 actual HKB calls (21.4% fewer), median1.03×.
Disjoint support 870→864 calls, median1.06×. No general CPU advantage;
optional read-count optimization where maps truly share observed packets.
Stale support, changed endpoints and unrelated active factors exactly
match separate reads. No full target rank, fact or native execution.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_shared_overlap_product
