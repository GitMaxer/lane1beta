# G08 — Lossless compact atlas batch receipts

The G04 actual HKB API returns exact source pin and role lineage per ranked candidate, but repeated query/candidate rows replicate the same map witnesses in every serialized row. Temporary geometry does not require persistent duplication of that evidence. Diagnostic codec deduplicates geometry, individual pin/role atoms, per-row lineage index sets, and a common lineage prefix shared across the whole batch. Compact canonical format round-trips exact data, including each candidate's source and role identities, query refusals, metric evidence and read counters. Bounded parsing validates indices, canonical order, and a SHA256 checksum to detect accidental damage; checksum is **not** authentication and a restored receipt is not a live HKB lease or execution grant. Future use still requires independent current-owner requalification. No change to HKB or native storage.

Same 9 G04 fixture panels/2,304 ranked rows, same complete dataclass content and no extra HKB reads. Naive canonical JSON 21,917,084 bytes; first whole-set-dedup iteration 21,277,376 (only 1.03×); individual atoms+sets 762,569; final common lineage/delta format **364,526 bytes (60.13× aggregate, median 57.82×)**. All panels decode exact values and canonical bytes; median encoding 5.45× faster than naive `asdict` serialization, median restore 16.51 ms. This is serialized diagnostic transport, not resident memory, durable native state, or an external data source. Prior prototype results retained to expose the failed whole-set strategy. 5/5 tests cover parity, tamper detection, invalid references, and no execution grant even if a checksum is recomputed.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_compact_atlas -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_compact_atlas
```
