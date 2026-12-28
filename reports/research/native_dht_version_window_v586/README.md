# V586 / P3 — version-bound exact DHT current-resident memory view

**New detached candidate for the held P3 gate, separate from P1 [PR #45](https://github.com/GitMaxer/lane1beta/pull/45).** Receiver `0a8d6dcdc1cdc72f187ac3b916e3bac7499c84ed` (native tree identical to reviewed `a352312`); original Wave42 source qualification unchanged and passed. No native source path changed; diagnostic `tools/probes/deep_research/native_dht_version_window.py`. The [#42 review](https://github.com/GitMaxer/lane1beta/issues/42#issuecomment-8151930257) held old direct exact DHT retrieval because it lacked freshness, mutation and preallocation admission. [The accepted XCI compaction clarification #43](https://github.com/GitMaxer/lane1beta/issues/43#issuecomment-8154344156) also establishes that logical equality does not imply preservation of live object references. We integrate with that *existing* detached tool, not duplicate it.

## Why this matters

A complete numerical match on an obsolete resident snapshot is not a current memory retrieval. DHT native approximate multi-probe LSH considers a selected candidate set and is not equivalent to exhaustive exact scoring. The proposed explicit exact diagnostic view uses the current original pre-bind code per actual resident. It binds that view to the actual live DHT instance, scope, current physical episode allocator, last stored ID, geometry/roles, all exact immutable source/bound tuple identities and the expected bucket entries. A query returns a versioned immutable receipt with **execution_permitted=False**. A later consumer may explicitly revalidate the receipt against complete exact recomputation only while the same revision is current. No semantic fact verification, native recall replacement, answer generation, or active memory policy introduced.

## Mechanism and mathematical model

At admission, bounded geometry, resident count, index descriptor bytes and logical symbol visits are checked before copied index/validation tables. In particular at most two nonempty actual primary/secondary LSH bucket memberships per resident per shard; check exact bucket address, entry tuple, source code and bit-identical salience, no stale/foreign/duplicate/missing membership. Native bind of the original source/rôle must reproduce the bound code. Native `next_ep_id` must be strictly ahead, `shard_counts` current and prior methods stock. Query batch/geometry/result limits are checked before normalization/allocation. The descriptor estimate is an explicit preallocation bound model and count cap, not measured Python allocator/peak RSS. The index is immutable tuples of validated source refs and packed address bits; no persistent query cache, no mutable NumPy arrays.

For ordinary shard code, pack `p(c)=sum c_j << (j*b)`, `b=ceil(log2 L)` for block length L (at least 1), and count exact equal symbols by OR-reducing XOR within each fixed field. DG shard 1 uses the native Jaccard similarity over actual non-inactive block positions. Other shards use matching-symbol fraction. For resident episode `e`, compute the same scalar operations in shard order as native full-scan oracle: `score(e) = Σ_{s:sim_s ≥ 0.25} sim_s * (1 + 0.05 * sal_e)` with exact raw scores and hit counts, sort by descending score/ascending native ID. Normalize only for reporting if needed, not for order. Same query dedup optional within one verified window using exact code equality; no approximate search substitution, no returned execution permit.

A canonical state receipt hashes scope, geometry, allocator, roles, entire original source/bound/salience rows and exact membership. Each window has a fresh OS-random incarnation independent of native RNG; revision is hash(domain, scope, incarnation, epoch, previous revision, canonical state, explicit added/removed IDs). Revision is not a signature/attestation of semantic truth. Query and result are immutable, bound to revision and exact query digest; revalidation recomputes expected output and refuses modified/transplanted or stale receipts. Every public read checks actual owner and identity before and after the batch. Equal-state different owner rejects. Freshness covers exact query ingredients (not PPR graph/whole-organism clocks); all actual source/role/survivor/container and bucket tuple references must still be identical. No concurrent writers or ABA restoring exact original references/counters supported; explicit caller-owned quiescent window only.

Native append or eviction must be observed before refreshing. Exact set difference and contiguous native allocator advancement required (no silent add-evict gaps), last-stored lineage, survivor entries and survivor bucket membership references preserved. Full validated view is rebuilt transactionally; failed refresh does not change installed index/revision. A retraction removes a DHT resident, not the underlying replay payload or a semantic fact assertion. Explicit close releases all references before the already-reviewed native DHT tuple compactor runs on a quiescent disposable owner, then a fresh incarnation opens. The prior receipt does not revive after same-logical-state compaction; current exact hits and next actual write are checked. Stale receipt closure and independent foreign equal-state owner are separate controls.

## Actual native evidence, current-main receiver

Public official SHD test audio, decompressed asset SHA-256 `47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3`. Fixed recorded source inventory 11 IDs (see [summary.json](summary.json)); actual processing stops after required mutations, 616 genuine `DualHippocampus` episodic steps across two independently seeded capacity panels. Original event/input hashes recorded. Actual native `h.step` and `h.store_episode` with genuine EC/DG/CA3/context addresses; no synthetic inserted answer, no class-label training, no semantic language claim. Initial four-record pilot exhausted natural writes at capacity64, so expanded the fixed source inventory for sufficient real writes before final matched measurements; not a tuning/holdout accuracy claim.

| Panel capacity | Native ticks | Actual writes | Automatic evictions | Explicit native DHT retractions | Exact query rows on live transition windows | Stale/foreign refusals |
|---|---:|---:|---:|---:|---:|---:|
| 32 | 222 | 57 | 24 | 1 | 436 | 117 |
| 64 | 394 | 89 | 24 | 1 | 692 | 181 |
| Total | **616** | **146** | **48** | **2** | **1,128** | **298** |

All post-transition query hits/score raw sums/shard hits match independent exhaustive exact native scalar oracle; no stale/retracted ID returned. Old read receipt refused after native mutation and explicit retraction; exact current owner hash unchanged by retrieval or failed receipt. Two actual native compaction close→compact→reopen cycles preserve the full logical DHT state, fresh incarnation, fresh exact output and subsequent actual native write. Equal-value foreign independently restored native owner refuses old scope/window. Tests also challenge equal-value survivor replacements, wrong bucket with apparently live record, incomplete secondary membership, duplicate, signed-zero salience drift, unobserved allocation gap, changed bucket list identity, stale/forged query receipt and bounds. `Execution_permitted=False` throughout. No assertion that numerical matching makes the correct fact known; actual language output/teacher source revision/temporal truth remain separate.

Matched source read-window timing (CPU; 3 windows per capacity at capacity, +12 and +24 writes, 3 paired repeats each; actual recent 12 distinct queries and 24 queries with 6 unique; same pre/post receipt freshness checks for independent native full scalar baseline but scalar does not produce receipt SHA). Median window time in ms:

| Capacity/workload | Packed exact checked | Packed exact + query dedup | Guarded native scalar full comparator |
|---|---:|---:|---:|
| 32 / distinct 12 | 1.493 | 1.446 | 2.912 |
| 32 / repeated 24 | 2.832 | 1.718 | 5.584 |
| 64 / distinct 12 | 2.444 | 2.296 | 5.865 |
| 64 / repeated 24 | 4.286 | 2.107 | 12.285 |

All 12 timing windows and all 3 paired repetitions exact for every result. Repeated work reduces actual scored resident rows by 75% within the same verified window (64 capacity repeated 4,608→1,152 across 3 windows), never across mutation. No comparison to stock approximate LSH speed/recall, no default replacement. Complete checked refresh rebuilding full index median 3.48 ms /5.63 ms, estimated descriptor budget maximum 125,952 /229,376 B; not a peak RSS or end-to-end inference claim. Refresh is currently complete rebuild, not incremental update—next useful experiment is incremental exact refresh with survivor and allocator guards kept.

## Reproduction

[Raw summary](summary.json) contains every actual event/receipt, source inventory, timing samples, score tuples, allocator and rejection counts. [CPU tests](pytest.txt): **102 passed**, including new DHT window tests, current-main native hippocampus/compactor tests and source qualification. [Wave42 source gate](source_gate.txt) unchanged. Use project CPU dependencies and official public SHD test HDF5:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/probes/native_dht_version_window_v586.py --asset /path/to/shd_test.h5 --out /path/to/summary.json
python -m tools.probes.prepare_wave42_release_source_qualification --record wave42-release-01d21b2
python -m pytest -q tests/test_deep_research_native_dht_version_window.py tests/test_cam_dht_tuple_intern.py tests/test_dual_hippocampus.py tests/test_hippocampus_audit_fixes.py tests/test_v25_hippocampus_i17_regressions.py tests/test_integrated_hippocampus.py tests/test_zano_source_qualification.py
```

## Next gate

Use this exact guarded owner view as a foundation for explicit **source version / semantic validity** composed with a native original-observation ledger. Separate logical history and current eligibility, valid-time versus transaction-time, conflicting observations/retractions, actual matching raw free output and retained knowledge. No synthetic output/rerouting, missing ancestry refuses; do not claim a version-scoped score is true or infer missing evidence. Benchmark incremental index refresh at same actual source updates, refusal/eviction and memory budgets against current rebuild; separately test actual native query lifecycle and larger capacities. Native current default approximate search remains authoritative; package is separate from main and P1 review.
