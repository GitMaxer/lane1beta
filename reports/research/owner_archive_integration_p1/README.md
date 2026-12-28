# P1 / V580 — exact incremental metadata accounting on current main

**Status: opt-in review candidate for #42, not promoted to the native runtime.**
Source receiver `5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f` (main at the start of this work); reference archive package `6990a2144d48ebe8288675fbf3962b93e69c4141`. The branch contains only the isolated archive package, its focused tests and this probe/evidence. No native core, standard checkpoint, private weights, tokenizer, learning, or default path changes. The larger research branch is not merged into main.

## What improved and why

The format stores content-addressed exact tensor payloads and an authenticated JSON manifest. In the previous streaming writer, every accepted append serialized the entire history to compute a safe aggregate length; the conservative path then serialized tree/series metadata again to compute the outer envelope bound. For N similarly sized frames, *that accounting work* scales as O(N²) in the cumulative metadata size, even before eventual seal; this is not a complexity claim for the entire encoder. New tensors, full-frame hashes, compression and copy-on-write rollback still cost real work.

For the identical compact sorted-key JSON encoder, `len(JSON([x1,...,xn])) = 2 + sum(len(JSON(xi))) + max(0,n-1)`; the surrounding object byte count is the empty-list object length plus these array contributions excluding brackets. Count the new canonical record/frame/manifest row only, add one comma for a nonempty predecessor, retain exact payload lengths, and commit all counters only after admission. `max_meta`, `max_bytes`, frame/record/depth and receipt checks are retained. The metadata codec selects compression only if the total encoded envelope shrinks, so its uncompressed byte count plus header is a safe upper bound. Near a potentially exceeded cap, fall back to actual canonical compression and exact byte check. Seal checks counter consistency against actual serialization and preserves the original digest. JSON uses escaped canonical strings (including Unicode). No sample-based size estimate, approximate payloads, lossy weights, or changed archive format.

`open_owner_archive(owner, run_id, *, split=False, **options)` is the first proposed public explicit full-first entry point. `split=True` selects the smaller resource-split archive, with legacy experimental constructor defaults preserved. `exact_receipt_each_append=False` is explicit in the benchmark: a bound until seal (or near-cap exact check), not a claim that an early exact digest was generated. Standard organism checkpoint path is unchanged. The caller supplies distinct run scope and separately trusted archive digest; not a cryptographic identity signature. The original no-overwrite POSIX publication has a fail-before-write guard when OS directory-fsync/no-follow flags are unavailable; Windows atomic durability still needs a native separate qualification and is not claimed here.

## Actual paired experiment (raw [summary.json](summary.json))

Three fixed public Spiking Heidelberg Digits test records (IDs 42, 631, 1709, respectively 4,194 / 10,699 / 11,987 raw events), original decompressed SHD asset SHA-256 `47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3`. Real events grouped deterministically into 96 temporal bins over 1.6 s and 64 grouped input channels; no cropped events. 64-output actual CPU GenesisSynapse, three distinct initial seeds. Each owner had 96 actual physical steps plus a genuine 25ms native trace-aging operation and one structural plasticity operation after 12 steps (204 pruned + 204 sprouted per owner; changed mask entries 378,380,384). This is an archive benchmark, not an SHD classification task or new generalization reserve. No class labels used. Public source inventory/actual raw-event and raster hashes recorded.

Reference and candidate run in the same pinned-main native process with identical captured observations and option settings (delta depth3, bound mode); 3 paired repeats per owner/length/mode, interleaved order. Timed includes append + seal, including encoder's own reconstruct/hash and budget checks; capture separately logged, not in timed encode. Independent producer/reader processes; actual archive files use authenticated no-overwrite publication. Median of each owner's three repetitions, then median across owners:

| Frames | Mode | Old encode+seal (ms) | New (ms) | Speedup | Reduction | Total bytes over three owners (both arms) |
|---:|---|---:|---:|---:|---:|---:|
| 24 | full | 106.65 | 80.65 | 1.32x | 24.4% | 194,904 |
| 24 | split | 120.34 | 82.30 | 1.46x | 31.6% | 147,893 |
| 96 | full | 1055.50 | 433.13 | 2.44x | 59.0% | 686,884 |
| 96 | split | 854.45 | 299.59 | 2.85x | 64.9% | 479,128 |

All 12 archive cells (all 3 repeat pairs each) byte-identical to reference; per-case observed speedups 1.13x–3.14x. Fresh independent reader process random-seeked **720/720** frames with exact full native tree digests, then loaded each in a fresh native receiver and executed **720/720** actual subsequent matching drive/state steps, including before and after real topology changes. Probe stores raw frame and next-step digests, per-repeat timings, per-archive sizes and SHA, reference individual module hashes, receipt manifest hash and distinct PIDs. Split vs full at 96 snapshots stores 479,128 vs 686,884 B (30.25% less) in this panel; this is not solely due to the new optimization, bytes were unchanged vs prior encoder. Decoder source is unchanged; no speedup in native simulation, disk I/O, memory peak RSS, full organism, GPU or energy is claimed. Timing on one CPU environment only, no OS cache flush, no concurrent writers or Windows qualification.

## Reproduction

Fetch reference SHA into a local clone (do not merge). Run from candidate branch root with repository torch/numpy, pytest and h5py; official public `shd_test.h5` only. Create fresh reference and output directories. Example:

```sh
REF=$(mktemp -d)
for f in __init__.py resource_owner_checkpoint.py resource_owner_timeline.py resource_column_archive.py tensor_payload_codec.py checkpoint_series.py tensor_tree_history.py durable_owner_history.py streaming_owner_history.py; do
  git show 6990a2144d48ebe8288675fbf3962b93e69c4141:ziwago/research/$f > "$REF/$f"
done
WORK=/path/to/new/isolated-work
python tools/probes/owner_archive_p1_incremental.py --asset /path/to/shd_test.h5 --reference "$REF" --work "$WORK"
# Pass the SHA output by producer via a trusted independent handoff.
python tools/probes/owner_archive_p1_incremental.py --asset /path/to/shd_test.h5 --work "$WORK" --verify --expected <trusted-manifest-sha> --out /path/to/summary.json
python -m pytest -q tests/test_research_{resource_owner_checkpoint,resource_owner_timeline,resource_column_archive,tensor_payload_codec,checkpoint_series,tensor_tree_history,durable_owner_history,streaming_owner_history,owner_archive_incremental}.py tests/test_archive_boundary.py tests/test_v22_checkpoint_memory.py tests/test_wave36_segmented_checkpoint_plan.py tests/test_native_generation_protocol_seam.py tests/test_wave34_native_generation_rollback.py
```

[Final focused pytest log](pytest.txt): 45 passed including 25 isolated archive tests and 20 existing native regressions, CPU Torch 2.6.0; this is not a complete native suite. Prior package copied onto exact-main receiver was 20/20 focused tests before change. New tests compare exact incremental JSON length and payload counters, unicode/dedup/resize, near-cap transactional refusal, exact full/split digest and unchanged source state, explicit full-first and foreign instance refusal, unsupported platform refusal before file creation.

## Admission and next review

Keep this opt-in P1 patch independently reviewable; no default activation. Check current receiver SHA again if main moves, real application workload distributions and memory peaks; seek latency remains a tradeoff full vs split. Native Windows publish (directory-durability semantics and collision handling), hostile concurrent directory, and live multi-writer are not qualified. The protected core, private checkpoint and full-system G3 gates remain separate. Research source and original protocol: https://github.com/GitMaxer/lane1beta/blob/6990a2144d48ebe8288675fbf3962b93e69c4141/reports/research/DURABLE_OWNER_ARCHIVE_PROTOCOL.md ; review issue https://github.com/GitMaxer/lane1beta/issues/42.
