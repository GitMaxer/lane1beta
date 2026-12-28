# V583 / P1 — bounded immutable prepared index for repeated protected restore

**Opt-in candidate, native main receiver unchanged at `a352312e1feddc8a0db04be4af42655a156bafc4`, extends V582 `5c92c788f199908250905c6fe131e3f6294c02aa`.** This work removes repeated authenticated archive opening/metadata decoding for a sequence of restores. No native core change, no format change, no source-identity or receiver-binding guard weakening, no native default activation or merge. One-shot reader remains available and is preferable for cold/single seeks.

## Mechanism and exactness contract

`PreparedOwnerArchive(blob, scope, trusted_sha256)` invokes the same existing envelope/component/schema validator once on immutable bytes. It retains only immutable component bytes and recursively frozen parsed metadata: private dictionaries behind mapping proxies, lists as tuples, validated resource-series entries and fixed bounds in frozen/slotted structures. The input archive digest covers exact layout, alias, frame inventory and component bytes. No live reader parser dictionaries or mutable decoded tensors are retained. The original blob/file does not need to remain open; the handle represents the originally authenticated bytes, **not** an automatically changing view of a file. An altered file/blob is not accepted against the same trusted digest. Normal Python mutation of index fields, nested metadata, or replacement of component bytes is refused. Arbitrary hostile in-process code capable of overriding Python object internals remains outside the exclusive-caller trust boundary.

`restore_prepared_archive_into(receiver, prepared, frame_index, binding=...)` uses the exact same `_prior` / `_commit` contract as one-shot: actual receiver identity, independently supplied archive digest and scope, exact frame, one-shot intent, current head/layout, source fingerprint (all three full source checks), config/geometry, staged load, post-stage recheck, exact output data/layout and old dictionary rollback. A prepared handle cannot authorize another digest/scope, wider decoded/encoded budget than binding, or another receiver/frame. Prepared decoding invokes the same per-frame `TensorTreeHistoryReader.frame`, `CheckpointSeriesReader.frame`, and outer frame reconstruction and receipts; it merely uses the immutable counterparts of the parser's lists/dicts. Logical decode work, delta chain accounting, tensor shape/stride, raw SHA, content SHA and full-state checks all execute per seek. Distinct slots with equal tensor bytes remain distinct mutable tensors; true alias slots remain shared within a returned frame, and mutating a returned tensor has no effect on later frames. No tensor, decoded payload, owner state, SHA source-file or failure-decision cache. A lazy payload corruption that passes a rehashed envelope/component header still fails on its actual frame before touching a receiver; test covers it on both reader modes.

Bound preparation before metadata allocation by aggregate declared raw JSON bytes (outer + tensor + resource, up to 24 MiB, configurable lower), total archive bytes and the existing component/raw metadata limits. Frozen index conversion also caps total nodes (default 1,000,000) and depth, with stricter failure rather than expansion of prior admission. The receiver separately retains its own byte/work/head/source guards on every operation. This is a bounded **logical format/structure** contract, not universal allocator or peak RSS measurement. Immutable metadata duplicates the parser's transient objects at construction. Index is in-process only and cannot be serialized by the supported interface; no concurrent writer, live file tracking, whole organism, new Windows publication, GPU or cross-version source acceptance claim.

## Matched public SHD experiment

Native receiver/source `a352312`; current verified Python package fingerprint `7d4a3f92a83cbe4e09c62680b9ae7475a5c8f6661b0beeaedaa1c51ab41e678a`. Public decompressed SHD asset SHA `47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3`; trusted new producer manifest SHA `45365e1be1cc4b3a3b6f7c826261f1eb942037dc48d247392318363c5e1c4ed8`. Same source records 42/631/1709 and seeds 5811–5813 as V581/582; 96 actual physical steps and genuine age/prune/regrow per owner. All six full/split archive file hashes, every original frame/layout/next-step receipt exactly equal to V581. This is engineering reproducibility on the same panel, not new held-out behavior.

Independent producer and verifier processes. Same unchanged immutable serialized file bytes in one-shot vs prepared arms; same current V583 native source and runtime fingerprint. 24 distinct shuffled frames and 24 nearby/repeat frames (5 unique) per owner/format, 2 repeats with alternating arm order. Each repeat builds a new prepared index (construction time explicitly recorded, charged once in sequence totals). Each operation creates a fresh actual native receiver, binds an independent one-shot intent, restores, verifies full data/layout/CPU RNG and executes the genuine next native drive/state. Timed bind+restore excludes construction of receiver and subsequent physical step/post-checks; file already read into immutable bytes for both arms. One-shot opens and authenticates metadata each request; prepared does it once per sequence. Ordinary timing separate from `tracemalloc`. On one CPU host with normal scheduling and warm OS state, not cold disk or GPU.

| Format/workload | Paired operations | One-shot median ms | Prepared warm median ms | Warm speedup | Prepared build median ms | 24-request amortized mean (median over measured sequences), old→new ms/request |
|---|---:|---:|---:|---:|---:|---:|
| full distinct | 144 | 44.22 | 27.41 | 1.61x | 40.59 | 46.72→31.61 |
| full nearby/repeat | 144 | 44.01 | 26.87 | 1.64x | 40.82 | 46.70→30.19 |
| split distinct | 144 | 43.54 | 27.03 | 1.61x | 47.34 | 44.35→31.53 |
| split nearby/repeat | 144 | 42.92 | 27.50 | 1.56x | 67.57 | 45.81→32.17 |

**576/576 matched operations on each arm**, exact native data, alias/stride layout, CPU RNG before/after restore and actual next physical drive/state. Candidate warm faster on 562/576 pairs. Warm median reduction 35.9–39.0%; 24-request amortized mean per-operation reduction ~28.9–35.4% including measured preparation overhead. Cold first guarded request (actual first operation plus its preparation) instead slower: one-shot medians 44.95–47.49 ms versus prepared cold 67.65–98.43 ms. No claim that all workloads benefit. Observed warm p95 ~60–64 ms one-shot vs ~37–39 ms prepared; one-host observed tail only. Use explicit prepared mode for repeated seeks in the same authenticated archive, never as unconditional default.

Actual invalid prepared restore requests **42/42** refused (wrong frame/foreign/stale/wrong archive digest/receiver budget/config/consumed), **6/6** corrupt open refusals, **12/12** injected stage/post-swap failures verified unchanged data/dictionary/tensor/config/RNG and exact retry + physical continuation. Existing V581 direct and V582 source mutation/alias/work controls remain in the test suite. Raw [paired measurements and negative counts](summary.json), [pytest](pytest.txt).

### Retained-index cost (separate allocation probe)

| Quantity | Range across six actual handles |
|---|---:|
| Original serialized file | 137,513–242,552 B |
| Retained immutable component bytes | 122,133–238,572 B |
| Declared aggregate raw metadata | 577,824–582,040 B |
| Counted immutable index nodes | 72,066–74,064 |
| `tracemalloc` current Python allocated bytes after preparing | 2,931,910–3,127,109 B |
| `tracemalloc` peak Python allocations during prepare | 5,691,442–5,964,441 B |

Python allocation tracing started after original input blob was allocated, separate from timed runs. This is not whole process RSS/allocator/hardware memory; prepared mode intentionally trades ~3 MB traced retained Python allocation per 96-frame handle for lower repeated-seek latency. Bound handle lifetime and number in caller. Never keep all owner histories prepared implicitly.

### Next evidence-driven optimization

Measured [logical repeated payload visits](repeated_work.json) in actual 96-frame index metadata: within individual seeks across all frames, ~11,872,768 repeated raw-byte work per owner/format, overall ~47.6–48.3% of full and ~55.6% of split tensor logical decode work. This counts repeated stored payload keys and their ancestor visits (not measured time, not permission to reduce logical work budget). It motivates a **byte-bounded per-frame memo of verified immutable payload bytes**, if actual performance justifies it, preserving repeated logical ancestor charges and separate returned tensor slots. Keep guard receipts, native continuation, corruption and budget failures identical. Do not retain decoded mutable tensors or introduce source/receiver verification caching.

## Reproduction

Run in the candidate checkout with CPU PyTorch, NumPy, h5py and public SHD `shd_test.h5`. Fresh isolated output directory; producer SHA separately trusted and passed explicitly to verifier. This preserves current source fingerprint and archive data identity.

```sh
WORK=/path/to/new_work
python tools/probes/owner_archive_restore_v581.py --asset /path/to/shd_test.h5 --work "$WORK"
python tools/probes/owner_archive_read_v583.py --asset /path/to/shd_test.h5 --work "$WORK" --expected <trusted-manifest-sha> --out /path/to/summary.json
python tools/probes/owner_archive_repeated_work_v583.py --work "$WORK" --expected <trusted-manifest-sha> --out /path/to/repeated_work.json
python -m pytest -q tests/test_research_{resource_owner_checkpoint,resource_owner_timeline,resource_column_archive,tensor_payload_codec,checkpoint_series,tensor_tree_history,durable_owner_history,streaming_owner_history,owner_archive_incremental,owner_restore_contract,owner_source_identity,prepared_owner_archive}.py tests/test_archive_boundary.py tests/test_v22_checkpoint_memory.py tests/test_wave36_segmented_checkpoint_plan.py tests/test_native_generation_protocol_seam.py tests/test_wave34_native_generation_rollback.py tests/test_immutable_resource_history.py tests/test_weighted_source_rows.py tests/test_deep_research_native_count_latency_row.py
```

Final **178 passed**. Selected CPU tests include 112 existing current-main detached P1/P2/P3 and 20 native regressions plus archive/restore/source/immutable metadata tests. This is not full CI, G3, GPU, Windows or live whole-organism qualification. Keep V580–V583 packages opt-in; the next reviewer must decide actual adoption and any stronger target resource/ownership constraints. The separate current-main detached value history and maintainer safety changes are unchanged.

At publication, upstream main advanced to `a0f332aa01c344265bba2f3034c28209174ec433` through a docs/media-only change. The `ziwago` tree and tests/tools are byte-identical to the pinned receiver; no new native behavior was inferred and this branch does not overwrite that documentation.
