# G52 — call-local exact prepared role geometry

G51 saved source calls but numerical/source parsing overhead sometimes
offsets latency. New optional prepared engine deduplicates parsing canonical
packets inside the same call, exact current Frame serialization/hash once
per actual read, prepares immutable numeric query simplex arrays, and uses
incremental completeness counters. Original engine remains the comparison.
No source result reused across calls, no skipped reads, no changed role
identities, digest, candidate order, bound, refusal, recipe, or read budget.
Unchanged direct reference, exact dataclass comparison (including full
lineage/counters) on all samples. All source and query validation retained.

Benchmark 3 independent seeds 22721/22739/22751, 3 G51 controlled regimes,
8/32/64/128 candidates; fixed complete and best-first lazy separately.
Alternate paired wall timing order, 3 repeats; compare exact output objects
every time and owner dumps unchanged. Report per-regime/size CPU ratio,
source reads/inspected/bytes unchanged, numeric bound matrix bytes and
extra prepared query arrays plus input metadata cache. Numeric matrix
field remains bound-matrix bytes, not total working/RSS. No hardware claim.
