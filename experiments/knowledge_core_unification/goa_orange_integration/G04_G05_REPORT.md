# G04–G05 — Temporary atlas query and same-owner native C-to-role bridge

## G04: actual HKB atlas + geometric ranking

`rank_atlas_batch` consumes the existing receipt-qualified `cross_space.project_batch_current` and an observed target query anchor. It retains all source, map and target-query pins/typed roles. A locally learned `ContextMetric` can be used only with the exact map-version digest and matching width; its effect evidence IDs stay advisory, not authenticated merely by a version field. Optional `QueryRegion` filters are bounded to the current map/target digests and can exclude or abstain, never assert facts. Euclidean remains the default. No HKB write or new persistent store; every batch requalifies the live owner from HKB and reconstructs the map. Caller must serialize concurrent writers.

Actual HKB KnowledgeBody API on synthetic controlled sources and 9 independent fixture panels (3 seeds × 2/4/8D), 16 query anchors × 16 candidate projections each, same geometry and output as repeating one current query: 2,304/2,304 ranked rows and exact lineage, 144/144 top-1 in the clean synthetic fixture, HKB read calls **7,680 → 480 (16× fewer)**, median elapsed CPU 9.93× faster. No extra persistent coordinate storage; atlas coordinate/receipt and map numeric sizes reported per panel. This measures repeated local API reads, not network latency, external truth, language or a comparison to a different geometry. Batch does not cache permission across invocations.

## G05: current native C -> live typed RACR role lease

`select_native_roles` consumes only three issued, source-requalified single-role `LocalReadingSession` results from the same exact native bank as the existing `NKB2GeometryPort`. It requires the same original 64D cue and authoritative ZAP activation, certified threshold top-k and sufficient ranked evidence to reject a near tie; retains role-specific orientation/source and refuses foreign/stale/uncertified/ambiguous results. One explicit live reader authority enumeration qualifies all three results; existing coordinate/RACR authority checks are additional, not magically removed. Each chosen key becomes an existing live `RoleAddress`, with source/event/hash checked before `prepare_native_read`. The advisory selection digest binds the ranking receipt; it is not an execution or fact grant. No arbitrary transformed vectors injected. Default downstream bridge is observe.

External KnowledgeBody atlas and native acquired-page bank are separate authorities. There is deliberately **no** automatic map from external atlas receipts to native RoleAddress. A future mapping needs separately qualified observed source binding; do not promote the current component as end-to-end linguistic or external HKB readout.

- 4/4 integration tests for atlas including stale map, equal metric and exact batch; 4/4 for native selection including exact mixed role, duplicate tie, forged/stale/foreign results and incomplete zones.
- Two independent actual tiny Flat owners (seed 14107,14111). Actual acquired pages; known mixed-source component cue drawn from those pages; no independently learned language cue. 6/6 selected roles, 4/4 exact native traces vs direct existing RACR lease, 16/16 exact role/time rows and positive afferent joins over 88 physical ticks, unchanged owner checkpoint/bank. All four free generations `[]`, `no_mesh_event`. This proves native source-accurate transport under the measured setup, **not** semantic utility, learning or whole-organism success. ZAP activation during geometry selection is fixture-authoritative; physical session computes its own live activation.

Reproduce from repository root:

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange_integration.test_atlas_query experiments.knowledge_core_unification.goa_orange_integration.test_native_selection -v
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_atlas_query
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_native_selection
```

Machine-readable `ATLAS_QUERY_RESULTS.json` and `NATIVE_SELECTION_RESULTS.json` preserve all panels and failures. The scoped GOA-orange CI recomputes contracts and the actual tiny Flat transport probe, without replacing existing Tests or source guards.
