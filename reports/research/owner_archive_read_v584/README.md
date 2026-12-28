# V584 / P1 — byte-bounded per-frame verified payload memo

**Outcome: exact decode improvement, mixed protected end-to-end timing. Experimental opt-in only, disabled by default.** Builds on V583 `d5788f33d0aba3ab96fbce29d59c5fdd60e91515`; native receiver pin `a352312e1feddc8a0db04be4af42655a156bafc4` (main's later documentation-only `a0f332a` has the same native source tree). No native core or standard checkpoint changes, no format change, no automatic promotion. The V583 immutable prepared index and all V581 receiver/source/receipt/rollback contracts remain.

## Mechanism and exactness argument

The prior actual prepared-index analysis showed repeated tensor payload/ancestor visits in a single frame account for about half of logical decode bytes. Add explicit `payload_memo_bytes` to the prepared archive frame/restore API (default `0`, experiment `256*1024`, hard maximum min(4 MiB, decoded-frame cap), 256 positive-size entries). Memo is local to one invocation, not retained in the prepared index or shared across seeks. Only a frozen authenticated index may enable it. Cache value `(verified_immutable_raw_bytes, logical_chain_cost)` is inserted **only after** raw length and SHA-256 verification, including any recursively verified delta predecessor. Cache admission first-fit, skip entries too large for remaining cap or zero-length payloads; fixed entry cap bounds dictionary overhead. No mutable tensor or runtime state cached, no source or receiver guard cached, no change to checkpoints or native physiology.

For key `k`, original work `W(k)=n(k)+W(ref(k))` for a delta record (otherwise `n(k)`). All sizes nonnegative. On a miss, accumulate the same work counter recursively, so the recorded `work_after - work_before` is exactly `W(k)` even if an ancestor hit is charged. On a hit, charge the top `n(k)` plus `W(k)-n(k)` before returning verified bytes. Thus every logical traversal is charged identically to uncached decoding, including ancestors; a hit cannot turn an over-work-budget frame into success. Same frame decoded-byte/span budget, depth/record/schema, stored SHA and layout; per local slot create its own bytearray/tensor; restore stride and verify actual tensor digest; shared same-slot aliases and distinct equal-content tensors remain distinct as originally encoded. Every full-tree/resource/frame receipt and `_prior` / `_commit` check is retained. Memo cannot hide corrupted first payload decode. `return_stats=True` reports logical charged bytes, physical payload decode/raw bytes, visits, hits and retained bytes for diagnostics; **raw decoded-byte work is not measured bandwidth, actual instructions or energy**.

Synthetic negative controls: random 4,096-byte predecessor and delta, two distinct equal-valued delta slots + ancestor. Logical work uncached/memo exactly 20,480 B; actual payload bytes 20,480→8,192 B. All modes (0/4,096/8,192 B memo) refuse at logical budget 20,479 and accept at 20,480. Separate decoded-frame bound insufficient by 1 B still refuses. Exact strides and alias equivalence, mutation isolation on subsequent seeks, cap/entry/empty tensor checks, mutable-index opt-in refusal, bad memo cap, receiver no-mutation and exact subsequent restore, and a rehashed envelope with corrupted tensor payload refusal all tested. Memo raw bytes are bounded, but Python metadata overhead, transient decoder scratch, allocator peak RSS/device resources were not measured as whole-system memory.

## Actual real SHD matched experiment

Three public SHD test recordings 42,631,1709 on the pinned native main receiver with new verified Python source fingerprint `050417b6d00732b74d34ed0791472aaf117061ad62b91d88b83a1c45111ce6e1`; trusted writer manifest SHA `dd467a5fd840a161685d0b4cff0ef59baba5a8fc679823f82fc6fdcd467d8c4a`. Actual 96 native ticks per owner, true aging and prune/regrow, seeds 5811–5813 (same panel as V581–583, not independent generalization reserve). All six full/split serialized files and native frame/layout/next-step digests exactly equal V581. Original public SHD asset and source hashes pinned in producer manifest. This is a paired engineering experiment.

Independent producer and verifier processes. Same prepared immutable index and verified source pin in both arms. Decode-only sweeps all 96 frames of each file, twice paired interleaved, with exact full state/layout checks; per-frame logical-work metrics collected separately outside the timing. Protected restore compare 24 distinct shuffled and 24 nearby/repeat (5 unique) frames, 2 paired repeats per file/workload, alternating arms. Fresh receiver and one-shot binding, all three full on-disk source checks, verified state/layout/global CPU RNG and actual next native drive/state. Guard timed bind+restore excludes index construction (shared by arms), receiver construction, subsequent physical tick and external checks. CPU on single host, warm cache, ordinary uninstrumented timing, not whole organism throughput/device energy.

### Raw frame decode and logical work, pooled 288 actual frames per format

| Mode | Logical work B, both | Physical payload raw work B, uncached→memo | Reduction | Full frame decode median ms, uncached→memo | Reduction |
|---|---:|---:|---:|---:|---:|
| full | 74,177,280 | 74,177,280→38,558,976 | 48.02% | 2.495→2.054 | 17.7% |
| split | 64,084,736 | 64,084,736→28,466,432 | 55.58% | 4.017→3.434 | 14.5% |

Cache hits 3,783 per format; maximum retained memo payload bytes per individual frame full 168,968, split 103,688; max entries 18/15. All logical work identical, exact 576/576 frame receipts, two paired timed repetitions for 1,152 decode pairs. No evidence of sharing across seeks or lowering the limit. Split resource series decoding unchanged. Repeated raw work is substantial, but guard/source checks and native stage/commit dominate the end-to-end path.

### Protected total bind+restore (median, ms)

| Mode/workload | Pairs | Uncached | Memo | Interpretation |
|---|---:|---:|---:|---|
| full distinct | 144 | 35.498 | 37.181 | 4.7% slower |
| full nearby/repeat | 144 | 36.090 | 34.101 | 5.5% faster |
| split distinct | 144 | 37.220 | 37.865 | 1.7% slower |
| split nearby/repeat | 144 | 35.152 | 35.482 | 0.9% slower |

**576/576 paired guarded restores, exact layout/data/actual next physical steps and RNG per arm.** Memo faster for 295/576 total pairs, no robust protected end-to-end speed improvement. Do not equate 48–56% lower raw payload decode work or 14–18% faster isolated frame decoding with native runtime acceleration. Additional actual prepared guard memo-enabled controls: 42/42 invalid restore refusals, 6/6 corrupt opening refusals, 12/12 injected staging/post-swap rollback and exact retry + physical continuation. Existing one-shot and no-memo remain default; new optional reader proof may be useful for archive inspection or raw repeated frame reads, not automatic promotion into strict restore.

A separate exact V583 reference decode-only vs V584 memo-disabled check on 288 paired frames (144 per mode), same bytes and outputs, gave full 3.361→3.237 ms, split 4.268→4.505 ms. Mixed modest timing differences; not a claim of universal default regression-freedom/acceleration. [Raw baseline](default_baseline.json), [paired measurements and actual memo work](summary.json), [pytest](pytest.txt): **186 passed** across isolated archive tests, 20 native regressions and 112 upstream detached tools tests. Not full CI/private G3/hardware qualification.

## Reproduction

Run in the candidate checkout with CPU PyTorch, NumPy, h5py and official public SHD `shd_test.h5`, fresh work directory; pass the trusted producer receipt to the independent verifier. Use no other native source while comparing.

```sh
WORK=/path/to/new_work
python tools/probes/owner_archive_restore_v581.py --asset /path/to/shd_test.h5 --work "$WORK"
python tools/probes/owner_archive_read_v584.py --asset /path/to/shd_test.h5 --work "$WORK" --expected <trusted-manifest-sha> --out /path/to/summary.json
REF=$(mktemp -d)
for f in $(git ls-tree -r --name-only d5788f33d0aba3ab96fbce29d59c5fdd60e91515 -- ziwago/research | grep '\.py$'); do
  git show d5788f33d0aba3ab96fbce29d59c5fdd60e91515:"$f" > "$REF/${f##*/}"
done
python tools/probes/owner_archive_read_v584_baseline.py --work "$WORK" --expected <trusted-manifest-sha> --reference "$REF" --out /path/to/default_baseline.json
python -m pytest -q tests/test_research_{resource_owner_checkpoint,resource_owner_timeline,resource_column_archive,tensor_payload_codec,checkpoint_series,tensor_tree_history,durable_owner_history,streaming_owner_history,owner_archive_incremental,owner_restore_contract,owner_source_identity,prepared_owner_archive,tensor_payload_memo}.py tests/test_archive_boundary.py tests/test_v22_checkpoint_memory.py tests/test_wave36_segmented_checkpoint_plan.py tests/test_native_generation_protocol_seam.py tests/test_wave34_native_generation_rollback.py tests/test_immutable_resource_history.py tests/test_weighted_source_rows.py tests/test_deep_research_native_count_latency_row.py
```

## Decision and next gate

Keep default disabled. The current package is now substantially better supported than the initial full-owner branch, but further micro-optimization of decode is not the highest priority for integration: gather hard isolated workload memory/RSS and high-width native continuation, and resolve receiver ownership/concurrency and Windows publication gates before claiming production readiness. If optimizing strict restore again, profile stage/source/receipt checks first and seek exact equivalent work reduction, not guard removal; V582/583 already improved the largest measured costs. Do not claim GPU, hardware energy, full organism or whole-private-checkpoint qualification; reviewer still decides inclusion. Main native code not altered by this branch.

At publication upstream main advanced to `0a8d6dcdc1cdc72f187ac3b916e3bac7499c84ed` through documentation/media/translation-only commits; `ziwago`, tests and tools are unchanged versus the pinned native receiver. No upstream documentation is overwritten.
