# V582 / P1 — faster protected restore without relaxing source or layout admission

**Opt-in review candidate for #42, based on native main `a352312e1feddc8a0db04be4af42655a156bafc4` and V581 `0a682159bed1b95a6b3957d5ff15aa23b1bc8172`.** No native core/runtime checkpoint changes, no automatic promotion. The source and receiver bindings, immutable archive, format, single-use intent, strict budget, stage/commit/rollback and actual continuation requirements from V581 stay in effect. This work measured the actual protected reader path before optimizing it.

## Profile and mechanism

On 8 matched actual V581 full and split restores, `runtime_source_sha256` (two full source checks per restore, plus one at bind) was ~55–61% of cumulative profiled restore time. Repeated `Path.relative_to`, `pathlib` traversal/path construction and layout key sorting dominated; archive reader construction and tensor materialization were also visible. Reopening an archive or caching a mutable receiver would not address the largest cost and might weaken admission.

1. `owner_source_identity.source_tree_sha256` computes **the same native fingerprint** `H({relative POSIX path -> SHA256(entire file bytes)})`, with `os.walk` directory traversal, relative path once per directory, ordinary file open and same canonical `data_sha256` hash. It does not store sizes, mtimes or previous file digests, does not skip actual source-file reads, and preserves all three source checks. Directory symlinks are not traversed; readable regular file symlinks have the same behavior as reference, unreadable/matching nonregular paths fail closed. All `.py` files and Unicode/hidden paths included per native rule in the verified Linux environment. The reference native fingerprint remains unchanged; optimized helper is only called by the opt-in archive contract. This is on-disk source identity, not proof of loaded code, hardware, concurrent filesystem/ABA or Windows semantics. Exclusive source trust boundaries are unchanged.
2. Layout ordering still uses the canonical typed `data_sha256(key)` and then hashes **all** slot/stride/shape/dtype/alias records. A small bounded LRU caches *only* this pure key-order digest for exact immutable strings of at most 128 code points, up to 256 entries; other keys use the original function. No tensor, native owner, archive, decoded state, runtime-source hash or file metadata is cached. Keys have at most 512 UTF-8 bytes and values are 64-character digests, <148 kB of represented key/digest bytes at cap (not Python allocator overhead or RSS). This reuses ordering work, not guard decisions.

Unit controls compare actual package digest to native reference; mutate a file with the same length and reset its mtime; verify rename/add/remove, Unicode/hidden names, symlink files/directories and missing target, and fail closed on matching directory. The receiver test mutates real temporary source file bytes *after* bind with unchanged size and mtime and verifies refusal and untouched receiver. The layout test compares complete reference receipt, distinct/aliased slots and transpose stride, cache cap and long-key fallback. No hash shortcuts based on metadata or mutable tensors.

## Matched public SHD experiment

Exact native source files at the current candidate fingerprint `c4518579010c250a9eca8e204038293371933a5810e50f2086577f4b98929c79`. Writer manifest SHA `4b03024f211a082e1f3e108ef741d8bac631dfd6b625b3640837db2a2ec1ba64`, public decompressed SHD asset SHA `47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3`. Same three actual records (42/631/1709), native seeds 5811–5813, 96 physical steps and genuine trace-aging/morphology per owner as V581. New producer replay reproduces six V581 archives byte-for-byte, and all original native/layout/next-step receipts. No new held-out task or classifier/generalization claim.

Compare V581's exact reference guard loaded from pinned reference research source (individual module hashes in raw summary) versus V582 candidate guard in **one same current-main CPU process, same immutable archive bytes and same independently supplied current source pin**. Both check identical actual source package files, data and layout, with native computation from the same receiver. For each of 3 owners × 2 formats, fixed 24 distinct shuffled indices and 24 nearby/repeated indices (5 distinct), 2 paired repeats with alternating arm order. Both bind a fresh actual receiver and restore matching state/layout, consume one-shot intent, preserve CPU RNG, and execute the same physical next drive/state. Independent verifier process from producer. Timed bind and restore separately, excludes receiver construction, subsequent native step and the external post-checks. Total = bind + restore, no capture, no GPU/energy/RSS claim. Warm OS cache; a single host, timings include normal scheduling variation. Profile separate from ordinary measurements.

| Format / seek workload | Matched pairs | Old bind+restore median ms | New median ms | Speedup | Reduction |
|---|---:|---:|---:|---:|---:|
| full distinct | 144 | 61.90 | 43.77 | 1.41x | 29.3% |
| full nearby/repeated | 144 | 65.27 | 43.74 | 1.49x | 33.0% |
| split distinct | 144 | 67.00 | 46.97 | 1.43x | 29.9% |
| split nearby/repeated | 144 | 68.30 | 46.33 | 1.47x | 32.2% |

**576 paired cases, 576/576 data/layout/native-next/RNG parity per arm**; 560/576 observed candidate faster (not a universal guarantee). Reference vs candidate source scan alone median over 12 paired full source scans 10.626→5.095 ms (2.09x), all 24 digests exact. Timed restore alone pooled medians old 48.36–54.94 ms, candidate 35.95–38.84 ms (bind excluded); same direction for distinct and nearby. Observed total p95 reference 151.64–169.66 ms vs candidate 60.97–67.94 ms, noisy one-host tail not a service-level guarantee. Under `cProfile` unoptimized source scans contributed 0.513/0.928s full, 0.564/0.920s split; optimized source scan 0.160/0.444s and 0.153/0.455s in respective profile runs, with every full SHA source check retained. Instrumented times are not ordinary timing values. Reader init now represents a larger portion, motivating separately bounded immutable-reader/decode work, not a reason to waive source checks.

- In the matched comparator also 60 invalid-operation refusals across the two arms (wrong frame, corrupt/wrong digest, foreign receiver, stale head, consumed token). No mutation.
- Separate V581-style independent requalification with the optimized candidate on *the same new files*: **576/576 exact guarded restores, 576/576 layout and next physical steps, 576/576 CPU RNG unchanged, 36/36 refusal controls, 12/12 injected staging/post-swap rollback and exact retry.** These overlap archive sources with matched benchmark; not additional independent data or broad competence.
- Raw [paired timings and profile](summary.json) and [guarded requalification](guarded_requalification.json) include source and frame hashes, per-pair timings and counts. Final [pytest](pytest.txt): **171 passed**. Selected CPU tests include current-main detached P1/P2/P3 and native regressions as well as archived restore guards and source fingerprint negatives. All source code, math, reader and trust limitations from V581 remain; no live activation or full G3/Windows atomic publication qualification.

## Reproduction

Use CPU PyTorch, NumPy, h5py and public SHD `shd_test.h5`. Run with pinned current candidate checkout. Extract V581's small research package into a new reference directory without altering native receiver:

```sh
REF=$(mktemp -d)
for f in $(git ls-tree -r --name-only 0a682159bed1b95a6b3957d5ff15aa23b1bc8172 -- ziwago/research | grep '\.py$'); do
  git show 0a682159bed1b95a6b3957d5ff15aa23b1bc8172:"$f" > "$REF/${f##*/}"
done
WORK=/path/to/new_work
python tools/probes/owner_archive_restore_v581.py --asset /path/to/shd_test.h5 --work "$WORK"
# Independently receive the explicit trusted manifest SHA printed by producer.
python tools/probes/owner_archive_read_v582.py --asset /path/to/shd_test.h5 --work "$WORK" --expected <trusted-manifest-sha> --reference "$REF" --out /path/to/summary.json
python tools/probes/owner_archive_restore_v581.py --asset /path/to/shd_test.h5 --work "$WORK" --verify --expected <trusted-manifest-sha> --out /path/to/guarded_requalification.json
python -m pytest -q tests/test_research_{resource_owner_checkpoint,resource_owner_timeline,resource_column_archive,tensor_payload_codec,checkpoint_series,tensor_tree_history,durable_owner_history,streaming_owner_history,owner_archive_incremental,owner_restore_contract,owner_source_identity}.py tests/test_archive_boundary.py tests/test_v22_checkpoint_memory.py tests/test_wave36_segmented_checkpoint_plan.py tests/test_native_generation_protocol_seam.py tests/test_wave34_native_generation_rollback.py tests/test_immutable_resource_history.py tests/test_weighted_source_rows.py tests/test_deep_research_native_count_latency_row.py
```

## Next narrow gate

The next optimization is prepared bounded immutable archive metadata / per-seek verified payload dedup only if repeat patterns and strict work-budget behavior justify it. Preserve byte-identical archive, current head/layout per commit, source version and refusal outcomes; never re-use mutable tensors across distinct slots. Current package still needs independent maintainer review, target hardware memory/latency, ownership/concurrency and Windows publication qualification. Main is not merged or altered by this research branch.
