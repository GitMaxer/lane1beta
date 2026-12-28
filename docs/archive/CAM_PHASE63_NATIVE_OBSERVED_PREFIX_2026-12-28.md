# CAM LXIII: strict observed prefix and consumer-first exact budgeted replanning
**Default-off actual native evidence integrity experiment; distinguishes graph closure from observed source closure and explicitly measures coverage cost.**

LV's graph-level prefix plan eliminated missing earlier path nodes in returned PPR metadata, but the native language consumer receives a subset of those planned IDs. A graph-closed plan is not a consumer-closed receipt. For actual per-call observed set O and the earlier acquired/valid/resident metadata allowlist E, distinguish:

1. Native naive plan and graph-closed LV plan (baseline).
2. Strict observed-prefix guard: retain a planned source only when its entire earlier attested path prefix is present in the **same actual** accepted receipt O∩selected. Never inject/backfill a missing predecessor, treat an orphan as a new root, or alter a retained score.
3. Consumer-first replan: intersect the raw native recalled sources with full exact metadata eligibility E, then choose at most the same budget B sources using the actual per-source scores in that same observed receipt. Every disjoint witnessed path contributes an intact prefix that truncates at its first unavailable predecessor. The multiple-choice prefix knapsack exactly maximizes sum of observed nonnegative source relevance (negative native scores contribute zero to selection only). Return original selected native scores unchanged. Replan is a consumer-only scope; direct lookup/PPR calls in it explicitly reject. No source newly produced or promoted by the plan, no answer label or future target in selection. Replan can retain an actual source that was already present in native raw recall but excluded by the graph-first plan; this is not source synthesis. Native language vote remains maximum of its actual eligible source contributions.

## Pinned LV read-only shadow audit (separate source and seeds)

No new physical call or score is inferred from old receipts. Independent script `tools/probes/cam_phase55_shadow_prefix.py` on actual LV raw gzip validates intact prefix and source admission, removes all 378 naive/182 graph-closed orphan IDs, retains 112/490 naive and 112/294 closed source IDs (22.86% and 38.10%); both leave 396/480 comparisons without admitted context. Since the archived raw token-level votes are maximum aggregation without per-source contributions, exact partial-source post-filter vote mass cannot be recovered. The source subset monotonicity provides fixed-receipt bounds: guaranteed/possible positive56/56 from224 naive,14/42 from154 graph-closed; vote mass naive0.93875/24.28009 and closed0.43881–2.20326/16.69809. These are intervals/envelopes, not fresh runtime outputs. All 3 actual stale/eviction controls in the previous archive were already rejected. [Separate shadow audit](cam_phase55_native_context_shadow_audit_2026-12-28.json). This is why zero orphans alone is not a win.

The fresh experiment below uses actual native raw, planned, strict and replanned receipts from the same real physical output, no additional physical time for alternate read-only filter arms, and per-source diagnostic status. Independent exhaustive prefix enumeration checks exact observed-source budget objective and source membership.

## Fresh native results

Seeds419/421/431, 51 actual terminal source stores, 342 actual training ticks, 120 native PPR graph comparisons, 192 actual Life read ticks, 960 consumer comparison groups (four root/midpath seed sources × five actual bitemporal scenarios). Actual feature/episode receipts and time cutoffs are matched; each alternate filter runs on same actual `out` without additional physical time. Three actual stale/eviction controls reject.

| Actual consumer measure over 960 matched receipt groups | Naive | Graph-closed plan | Strict observed | Consumer-first replan |
|---|---:|---:|---:|---:|
|Observed/retained source IDs (sum)|1134|924|658|1120|
|Unclosed descendant IDs|756|266|0|0|
|No admitted source groups|442|470|596|512|
|Positive-vote groups|378|322|210|280|
|Actual positive vote mass (sum)|82.210|73.926|23.197|29.845|

Relative to strict graph-first observed filtering, consumer-first replan retains 70.21% more actual observed source IDs, 33.33% more positive-vote groups (210→280), 28.66% more actual vote mass (23.197→29.845), and 33.33% more positive sources (378→504), while keeping zero orphan nodes. No-context comparisons fall 596→512; root/midpath positive counts 112/98→112/168. Exact observed nonnegative source relevance objective grows 195.002→330.243 (+69.35%). All replan selected sources already occurred in the native raw receipt and were still eligible: 4,200 raw-source IDs across the groups, 2,856 actual eligible, 1,120 retained by budgeted prefix closure, no inserted source. Source coverage is 39.22% of actual eligible IDs; the 512 empty groups remain a major limitation.

Earlier graph-side naive returned nodes104 incomplete→0 graph-closed, graph relevance cost4.33% in these fresh restricted queries. Native observed strict/replan results still have lower positive votes and vote mass than naive and graph plan; graph integrity does not establish semantic accuracy, and the fresh caller-declared temporal paths are not proven semantic dependency relations. Do not equate zero orphans with complete knowledge or unconditional improvement. There is no measured language answer accuracy here, only source integrity, budget objective, actual token-vote receipts and coverage. Keep the guard and consumer-first replan default-off until broader independent native evaluation. This is a more useful tradeoff than strict abstention alone, not universal win.

Independent exhaustive audit checks plan optimality, native actual source/score/diagnostic membership, strict orphan elimination, replan objective ≥ strict on same observed inputs, actual native votes cannot increase beyond unfiltered raw source votes, and stale root eviction. Source SHA 1e8d5e7a55fcfe44451a29b8c4fb3e9f2a94430065127ee447f9f75cde8f1658; [fresh raw gzip JSON](cam_phase63_native_observed_prefix_2026-12-28.json.gz) SHA 9070aad62866f19c630b7443b1f85b3ccebed7a497252e122e7c03a3eb60b241; [fresh independent audit](cam_phase63_native_observed_prefix_audit_2026-12-28.json) SHA a22564fbc5ba16f9aeed8e2b523637ec5eba1e1975ce1c2536a4fc40f6b9a514; old archive shadow digest 816982185357f7e684657ae0a5757ac3b1f9547de69be0d1ad556a22d920bdea. Unit1 passed.

## Research and context
- [Persistent context graphs, Microsoft Research](https://www.microsoft.com/en-us/research/publication/persistent-context-graphs-for-efficient-memory-compaction-in-llm-agents/): dependency-aware relevance and compaction.
- [TAGGRAPH temporal graph retrieval](https://arxiv.org/abs/2609.38353), [CompassRAG source-linked dynamic evidence](https://arxiv.org/abs/2612.14996), [MemConflict diagnostic benchmark](https://arxiv.org/abs/2605.20926). Motivate exact admission and explicit observed coverage, not implementation equivalence.
- [Pinned LV report](CAM_PHASE55_NATIVE_CONTEXT_CLOSURE_2026-12-28.md). The present exact native observed-source budget plan is distinct; no external LLM, fabricated predecessor, or overwritten token score.

G3_tested=false; release_permitted=false.

Local CPU contract: 3385 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
