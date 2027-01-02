# Merge-readiness: reproducible source dependency profiles, GY21

Pinned remote 9bfb4f5b59766ea1af9d54e620778a4418951498, tree d7cbd9c6f9b2491e4521a79979daf8f0385bdf7f (same tree as initial local555dc606). Read-only Git source inventory over 505 Python modules. Exact current SHA256/Git blob/size per included file, static admissibility table and README SHA in PROFILE_INVENTORY.json. Roots correspond to explicitly named caller objectives from GOA_STATIC_ADMISSIBILITY_TABLE.md and GY21 additions, not learned/default activation. 111 unique source modules across profiles; no runtime dependency on test/benchmark/integration-demo modules. No source package vendored into repo, no raw benchmark data in temporary profile copies.

## Profiles (overlapping, not add together)

|Profile|Source modules (eager / lazy-only)|Bytes|Entry boundary / scope|
|---|---:|---:|---|
|fast_visible_observed|10 (10/0)|125,340|fast_menu explicit hkb_visible/observed_fact_only only; shared types, pinned binding, qualified observation|
|fast_visible_observed_conservative|11 (10/1)|156,222|same plus unrelated law_catalog.nested_from_catalog lazy dependency; not required for fast entrypoints|
|logical_conditional_core|35 (34/1)|545,173|direct path_read, qualified_catalog_read, logical_orchestration, samecall reuse, recursive portfolio and right continuation|
|structural_hypothesis|34 (34/0)|467,968|direct actual current view/build/audit, strict max/maximal/interval, relaxed k3/QC, source/proposition diversity, focused object/source-set top-k|
|source_diagnostics|32 (31/1)|529,787|direct support/qualified source diagnostics, nested batch/cuts, recursive cuts, output-only explanation codec, GY21 context comparison/groups|
|native_readonly_preflight|25 (25/0)|388,420|direct typed handoff, role/sequence preflight, external acquisition/source correlation/refresh/durability contract checks; no native delivery|
|public_dispatch_full|94 (92/2)|1,441,009|all existing eager public cognitive_menu intents and lazy facade fallback|
|native_resource_dispatch_optional|96 (94/2)|1,481,379|stock_resource explicitly imports full public menu; separate broader optional profile, not minimal preflight|

Direct component profiles **do not** supply public GraphIntent/LogicalTask dispatcher aliases in full cognitive_menu or all selected-batch/navigation/clarification/repair public modes; use full profile for public dispatcher. Restricted fast profile excludes exactly two known out-of-scope function-local imports: fast_menu.dispatch fallback to cognitive_menu and law_catalog.nested_from_catalog to nested_reasoning. Conservative variant includes second only. Other intent fallback, historic class-module pickle serialization, or unrelated catalog nested API require broader profile, not a supported fast-only deployment. Direct HKB core is an externally supplied actual pinned runtime (SHA 68e2cecd...), not bundled; same caller-complete catalog and current owner/scope/version requirements unchanged.

## Dependency and SCC audit

AST resolves explicit relative imports, same-package qualified/standalone absolute imports, function-local lazy and try/except/if guards. Static closure is least fixed point for chosen roots + conservative edges (except explicitly declared fast exclusions), not proof of minimal possible runtime import or arbitrary dynamic callbacks. Eager SCCs none. All SCCs arise via lazy paths:
- full public: cognitive_menu ↔ fast_menu
- logical: nested_evidence_frontier_verify ↔ nested_evidence_obligations; nested_source_fixed ↔ nested_source_independence
- source diagnostics: nested_source_fixed ↔ nested_source_independence; recursive_source_cuts ↔ regular_source_mask
- full/native-resource broad includes all four; fast/structural/native-preflight none.
No unresolved local-relative or syntactically detected dynamic import calls in selected closures. This does not prove arbitrary alias-based imports, injected HKB/owner callbacks, reflection or native lazy branches; representative smoke only. Historical except ImportError aliases recursive_snapshot.* in right_recursive_continuation and anytime_snapshot.* in incremental interval/delta are contingent external developer fallbacks, **not** normal canonical relative-package dependencies; do not vendor or rely on them. Broad ImportError can conceal a real missing dependency if canonical deployment is broken; isolated smoke verified canonical imports without either alias. Native preflight has explicit lazy external hkb.core, numpy, ziwago native core/port/coordinates/physiology imports in actual native-specific methods; optional stock-resource path similarly. Actual owner Event/Page/role/current acquisition association and stock deps are prerequisites. No fabricated binding/native tick. Resource metadata fingerprint only in optional smoke.

## Isolated canonical-package smoke, actual pinned upstream HKB

Each profile source closure copied into fresh separate temporary namespace package, exact source hash checked per file, subprocess -I with only that profile path, all declared roots imported, actual external core loaded directly from authorized pinned file (not copied), original published chess Map unchanged (one exact upstream conflict revision for structural case). Loaded GOA modules all originated from that temp profile; no root checkout fallback or external scratch aliases. All 8 profiles passed representative smoke:

- fast restricted/conservative: actual HKB supported wood, 24 visible units; explicit observed B3 slot31 units and raw audit45; loaded10 modules, full fallback absent as documented.
- logical core: actual A conditional copper via orchestrate242, reused241, qualified catalog271 logical units; strict direct B fact22. Loaded34/35 (lazy frontier verifier not exercised).
- structural: actual upstream head conflict revised Map k3 interval verified766, exact max cardinality1 at694, focused objects841 and focused source sets927 independent complete. Loaded34/34.
- source diagnostics: actual B source diagnostic843, minimal cuts1484, GY21 context groups compact complete229, no HKB support qualification or writes. Loaded31/32 (regular mask lazy not exercised).
- native read-only: current actual B direct HKB graph proof independently accepted, no owner-certified native geometry, Readout refuses missing binding; pure inventory quote2432 page references upper, not physical measurement. Loaded25/25, no numpy/ziwago/hkb package external imports on this preflight refusal path. Actual native stock functions not exercised by this isolated smoke.
- full public: strict_path lazy fallback fact22, public graph witness253; loaded92/94 (optional evidence_schedule and regular_source_mask not exercised).
- native-resource optional: same full fallback/public graph plus actual input intent fingerprint only; loaded94/96, no stock physical query.

Actual Map version unchanged, no writes/execution authority. Two AST analyzer synthetic tests (relative/qualified/standalone imports, lazy guards, dynamic indicator and SCCs) green. Initial smoke harness incorrectly requested proofs.Query in structural profile (not needed) and omitted required current pin kwargs for native proof; corrected harness only, all profile sources unchanged. Not external generalization of every endpoint, no blanket merge. Regenerate inventory whenever source tree/entrypoint roots change; root current router agent strict-path exploration is separate and not included.

Artifacts: profile_inventory.py, test_profile_inventory.py, profile_smoke.py, PROFILE_INVENTORY.json, PROFILE_SMOKE_RESULTS.json, protocol/addendum. Reproducible CLI with --repo/--commit/--output, smoke --repo/--inventory/--reference. All source/fixture/runtime distinctions explicit.

GY22 repository packaging: exact frozen GY21 PROFILE_INVENTORY.json retained losslessly as PROFILE_INVENTORY.json.gz, original+archive SHA256 in GY22_BENCHMARK_ARCHIVES.json. Restore explicitly with gzip -dc or regenerate using pinned GY21 commit and the inventory CLI. This inventory does not include subsequent GY22 strict-path/ABI/fit diagnostics changes; regenerate for integration target. Explicit --repo argument and either --reference or exact --core/--fixture inputs, no embedded private machine paths.
