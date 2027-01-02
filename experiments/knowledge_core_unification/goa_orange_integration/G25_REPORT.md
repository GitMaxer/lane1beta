# G25 – bounded compact relation-path diagnostic receipts

Intern common source pins, typed role tuples, repeated edge data and
individual lineage sets. Preserve ordered paths, direction, unknown rank,
map digest, exact source lineage and HKB call counts. Canonical encoding
and SHA256 corruption check; wire is diagnostic only, never a live read
lease or cryptographic source proof. Refused paths retain no coordinates.
Validate table refs, duplicate JSON keys, nonfinite values, size cap and
canonical exact roundtrip; no source mutation.

12 actual controlled HKB panels, 360/360 exact restored path receipts.
Naive canonical JSON18,057,790B → compact602,299B (29.98×); strong gzip
baseline naive538,771B, compact alone actually larger. Compact+gzip199,573B
(2.70× smaller than gzip-naive). Median pack6.24ms, typed restore11.25ms;
setup, source qualification and Python object overhead separate. All
same exact source data, gzip baseline byte-exact but not typed restore.
No network/energy/native/semantic claim. Compact diagnostic transport
optional, no new authority cache.

Reproduce: python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_compact_relation_path
