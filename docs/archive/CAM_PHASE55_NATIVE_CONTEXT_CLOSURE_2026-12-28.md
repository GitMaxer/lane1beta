# CAM LV: budgeted actual native temporal-context closure
**Default off diagnostic; no semantic prerequisite assumption, no generated answer injection.**

Each path edge is an actual physically witnessed adjacent write in an explicitly declared presentation trajectory; these are context-order relationships, not inferred factual causality or universal semantic prerequisites. A native attested TemporalDHTIndex supplies resident source identities and exact witnessed edges; a separate native bitemporal index resolves caller-declared valid/acquired fact versions, refusing unknown or conflicting records. Native PPR supplies actual source relevance, with metadata admission before seeding and neighbor propagation. Given a fixed query budget, the planner selects an exact downward-closed set of path prefixes via multiple-choice dynamic programming:
`max sum score_i` subject to total selected ≤ budget and all earlier members of a selected path resident and eligible. If an earlier record becomes missing/ineligible, the path truncates there; the descendant cannot silently become a new root. Equal-score ties prefer smaller size and deterministic IDs. No unobserved temporal edge or retrieved value is fabricated. Recompute the plan from its exact native source digest and PPR scores on use; stale owner/index after actual eviction rejects. Only native address eligibility is applied, not an external answer/decoder.

## Actual evaluation
Fresh seeds269,271,277. 51 actual terminal stores, 36 witnessed temporal edges, 342 actual learning physical ticks. Four temporal paths of four episodes each plus an independent competing claim per seed. Five actual metadata-time scenarios (valid before/inside/after conflict, acquisition cutoff, before any acquired evidence) ×17 actual native seed addresses ×3 budgets=765 pairs, 1530 actual native PPR queries after plan and naive top-k filters. Independent brute-force prefix combinations verify all plan objectives. 96 actual read-only Life ticks and 480 paired native language-consumer comparisons on the same physically observed out objects. Three actual native DHT root evictions each block descendants and reject stale plans.

| Metric across matched queries | Naive native relevance budget | Context-closed plan |
|---|---:|---:|
| Unclosed nodes in planned set |1435|0|
| Incomplete naive/closed plans |456|0|
| Sum of selected native relevance |220.46201|204.69979|
| Unclosed nodes in actual native PPR returned set |1435|0|
| Actual language consumer positive vote comparisons |224/480|154/480|
| Unclosed nodes across actual language consumer receipt subsets |378|182|

Closure retains explicit source-context integrity for the native graph returned set at a 7.15% aggregate relevance cost. The downstream actual language consumer may naturally recall only a subset of the planned set; it does **not** automatically return a complete temporal context. No positive raw token vote increases after the eligibility filters. The lower vote coverage is a real tradeoff and not evidence of improved answer accuracy. A separate observed-prefix completeness control can be evaluated before use in the live language consumer. No semantic fact verification or generalized language claim.

Source SHA baeedaa7f3194800852f5bd4f6fd63bdbaa0417eac00eb80eaa3d33b957ea4e5; [raw gzip JSON](cam_phase55_native_context_closure_2026-12-28.json.gz) SHA 12cc355a6f96f06d4512f96d1e9304c84c53f58a6a3975f74365cdc2332c61cd; [audit](cam_phase55_native_context_closure_audit_2026-12-28.json) SHA 4d80bb72b7e6ac3a4699e2c65d26aa6de5ad68bbc9597c663b9ef8f2d7ade8a8. Unit3 passed; native source identities and exact within-owner rollback preserved.

## Research
- [Microsoft ReCAP persistent context graphs](https://www.microsoft.com/en-us/research/publication/persistent-context-graphs-for-efficient-memory-compaction-in-llm-agents/): relevance plus supporting context, adapted here to witnessed temporal paths and exact budget rather than agent messages.
- [Microsoft STRATA state inference](https://www.microsoft.com/en-us/research/wp-content/uploads/2026/12/strata.pdf): evolving state vs independent memory items.
- [MemCompiler state-conditioned memory](https://www.microsoft.com/en-us/research/publication/memcompiler-compile-dont-inject-state-conditioned-memory-for-embodied-agents/), [HippoRAG](https://arxiv.org/abs/2405.14831), prior native CAM XXV–XXVIII and XLVIII. No external model or semantic inference is imported in this implementation.

G3_tested=false; release_permitted=false.

Local CPU contract: 3366 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
