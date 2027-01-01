# Source-bound HKB multi-orientation certificate (Purple, 2027-01-01)

> Follow-up source-completeness audit: [complete issuance](../purple_hkb_complete_issuance_jan01/REPORT_RU.md) reproduces 12/12 false singleton proposals with coherently rehashed omitted/suppressed competitors. The original measured parity remains valid on genuine sources, but do not integrate as a global certificate without complete source issuance.


## What is new: bounded sparse route-conditioned HKB search

Previous [resonator P192](../purple_vsa2_resonator_p192/REPORT.md) and this cycle's earlier blind/fixed-role recurrence failed strong exact factor searches. Rather than introduce an attractive but incomplete recurrent winner, we keep current HKB content geometry as the certificate. If several independently grounded cues share a prefix (scope/context/time, predicate, ordered roles), decode each relevant joint-bound page once and evaluate each cue separately. For a single orientation or distinct prefix, retain the earlier optimized exact content_scalar path. No second stored flat field or learned weights; all decoded fields and facts are query-local.

The versioned candidate packet `hkb.route_certificate.v1` contains ordered separate outcomes, original direction/context, candidate/proof pairs, current generation/epoch and request hash, exact margin status, pages examined, and all retained source witness pins. Each route is ranked with the original HKB metric, bounded coverage/tie policy. A downstream Yellow/Blue consumer has a candidate proposal only; `execution_permitted=false`, `source_authority=false`. Distinct route scores are not calibrated across branch cues and never averaged. If two viable routes, or any within-route ambiguity, output ambiguous, no selected route. Unqualified schema/cue also blocks unique selection even if another branch is viable. This new interface is read-only, not a source write, inference grant, physical output or authorization lease.

The exact global certificate applies to the explicitly supplied finite list of route alternatives in *current trusted HKB sealed M*, not every semantic hypothesis in the universe. Query budgets: max 16 routes, max 16 hits per route, max 256 union pages. If union exceeds budget, do not emit partial candidates. Whole M generation and exact owner object checked, including owner namespace and epoch; returned hits checked via live `joint.factual()` with exact source witness hash and same metric against the actual source field (tolerance 1e-8). Refuse coherent rehashed corruption if its returned hit's values disagree with live source. This does not authenticate arbitrary forged memory directories or prove completeness beyond trusted M; metadata proofs are source-declared, not signatures. A hostile rehashed memory could hide non-returned candidates. Existing HKB's trusted immutable source plus global epoch is assumed; no arbitrary Python tamper security or concurrent atomic snapshot claim. `verify_current()` recomputes and compares completely, not accepting caller-provided hashes as authority.

## Matched evaluation, actual HKB code

Read-only checkout HEAD `780ba8d40ecbd8cc87ebb6a2f614712b097b3a7a`. Actual files:
- bound_world.py SHA256 0b5fbf850f8bae30a9111c02b0b7cfe2c5449c6827a3f2474eb3b18298f785a4
- superposition.py a6624fc5da138c2a995f6352267d654f2a9d22d249f238152a9030c3f9f1eb4b
- content_bound.py ca292b173f9eed1a0b7eb336b206cea3f8528aa9a65f8c725c1d0f942ac74400
- content_scalar.py 87f7b18941365aa054641932bce72a644f231f0ff47d269e1b22619be74e8c91
- joint.py 1819f8556febd2f745c74527e14416de593d37d5c6b295b75dabe73398748dd7

Three seeded source-disjoint HKB bound_world fixture families (4301,4327,4337) with 24,48,96 starting objects respectively; same tasks at D256/512 are correlated width replays, not double independent samples. Extend actual body with two independently authored source groups per new south context, original and independent reverse fields and distinct reverse-role identities. Each source write goes through actual Atlas and HKB journal. 366 query groups, 654 alternative-route evaluation instances per strategy; 366/366 exact full outcomes, ranking, all retained proof pins, selected route/status and request pin parity for shared and adaptive against current content_scalar independently. All strategies include same current-source retained-hit validation, same union-page preflight, owner, global epoch, and exact original final distance. Timing includes query validation and retained source proof checks; geometry build is excluded from query latency and separately recorded in results (about 15.8–171.5ms across panels).

Status across 366: 198 ambiguous, 96 unknown, 72 candidate_only. No execution/source authority. Across all six panels actual two-group duplicate acquisition causes ambiguity (6/6), single witness revoke removes duplicate authority and restores old exact winner (6/6), new context addition gives correct same object in new context (6/6), old context still correct (6/6). Old generation refuses at each mutation. Tests include source correction revision1 to independently known field; stale certificate refuses; corrected route differs from obsolete winner. Reverse patient role is recovered only in independently sourced south context (no reverse synthesis in original north). Source mismatch, unknown cue, absent schema/empty context, bounded page refusal, and coherent payload tamper checked separately.

### Results

CPU medians measured once per method per group; method ordering alternates shared vs scalar; adaptive last. Cache and timing variability possible, not a universal throughput claim.

| Pattern | groups | Shared page decodes | Scalar page decodes | Adaptive page decodes | Shared median ms | Scalar median ms | Adaptive median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| single |48|248|129|129|40.32|25.99|26.07|
| same prefix 2 cues |48|248|258|248|41.69|50.59|42.27|
| same prefix 4 cues |48|248|516|248|44.34|107.41|43.82|
| context ambiguity |48|472|276|276|85.47|55.77|61.45|
| direction ambiguity |48|496|272|272|81.11|67.80|61.01|

Four same-prefix alternatives: adaptive 2.45× median overall, D256 27.56 vs70.15ms; D512 57.95 vs224.45ms. Two cues 1.20× overall. Single/distinct prefixes: retain existing scalar and avoid material systematic slowdown from full shared decode; individual wall-clock timings vary. Detected unknowns empty routes do not need SVD. No evidence that this improves one source query or all traffic; correlated cue bundles are the qualifying workload.

For 48 starting objects, 3 seeds, four same-prefix cues, 18 `tracemalloc` query-only observations with same M, prebuilt geometry. Median peak traced allocations D256 adaptive 663,967 B vs scalar 670,605 B; D512 adaptive 2,429,613 B vs scalar 2,462,875 B. Not total RSS, BLAS unmanaged workspace, or persistent system memory. Same M stored payload and directory; no new persistent cache. Geometry still retains one scalar per layout; adaptive uses it for singleton prefixes. Per-query union map holds references to compatible slots; source field cache holds only retained facts, bounded by 16 routes ×16 hits.

### Strong flat live source control

Separate fresh seeds4307/4331/4349, same actual HKB source fixture (24 objects), D256/512, 18 cross-context/reverse-route query groups, 54 branches. Independent flat reference enumerates live Atlas body postings, obtains direct exact factual fields, computes ordinary metric and preserves proof; does not use HKB directory/pages. All 54/54 branch rank keys, scores (atol1e-10), coverage-derived eligible count, ties, statuses and proof exact parity. Flat live-source median 9.26ms vs shared M route search 63.59ms for this workload. Direct source fields remain faster and this is **not evidence of superiority over flat knowledge**. No matched RAM claim for flat; live Atlas authority overhead differs from bare memory lookup. This is a targeted speedup of existing HKB geometry on repeated independent cues only.

### Next_role boundary

[Next_role raw bridge](../next_role/REPORT.md) solves a different job: qualified external literal anchors, actual source charts, signed role occurrences and current query-source witness authority; historical independent raw fixtures 144/144 correct status+identity and 315/315 indexed/reference same-owner comparisons (see [composition](../next_role/index_composition_REPORT.md)). It can output observed and observed_negative only via that source proof. Our geometry packet cannot replace this authority path. The detached UKC01 pinned `knowledge_core.py` and `indexed_core.py` are absent in current checkout, so no rerun or comparable end-to-end timings claimed. A proper future handoff supplies current independently verified next_role source cue/role hypotheses and invokes this candidate search only after its no-authority gating; this experimental module deliberately does not pretend that HKB facet similarity reconstructs the raw source spans or signed evidence.

## Reproduction

Run standalone from this directory, substituting root checkout path. For a committed repository root, `PYTHONPATH` can point at repo root.

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/path/to/lane1beta
python -m unittest -q
python benchmark.py > results.json
python memory_probe.py > memory_results.json
python flat_control.py > flat_results.json
```

6/6 focused tests. No runtime/native Flat, physical ticks, output/EOS, learning, global weight changes, or main/shared branch writes. All new worlds authored synthetic but through real repository HKB Atlas, not fabricated lookup or simulated HKB. Recommended opt-in grouped-cue candidate certificate in laboratory only; current scalar stays default and raw source authority remains separate. No runtime admission.
