# Wave31 exact trace-boundary CPU optimization

Base `7a83444de87432a255976c8f5a8f0bf7ce8a1986`. No production checkpoint/weights modified, no GPU run, no backup cache activated. Independent full, masked-state, owner, clock, file and rollback verification remain unchanged; no digest is shared across verification calls.

## Byte-stream hashing

`organism/trainer_handoff.py`: avoid creation of split tensor views for a single logical <=8MiB chunk. All large multi-chunk and noncontiguous traversal remains the original algorithm. Within `data_sha256` an ephemeral, bounded (4096) memo is only for the immutable framed SHA sort key of exact built-in `str` dictionary keys. Repeated tensor content, digest outputs, file identity, and runtime state are not newly cached. All byte framing, typed keys, sorted-key ordering, omitted paths, signed-zero/NaN payloads, and tensor shape/dtype remain unchanged. Other types and subclasses retain their historical key hashing behavior.

Rejected arm: for a large contiguous CPU tensor, a single zero-copy uint8 array plus NumPy byte slicing was also exact, but measured 0.66x vs reference (17.26→26.08 ms, contended shared CPU). It is **not installed**. Preserve the existing multi-chunk path. Final retained-path retest showed 1.28x on repeated-small metadata synthetic and 1.27x actual tiny runtime exported-state hash; these are not disk-preflight or G3 measurements.

## Batched native supervision

`cortex/trace_frozen_replay.py`: original lookup read each target/foil as a separate scalar, with per-scalar transfer when on an accelerator. The optimized path copies only selected long IDs, looks up the original dictionary in the same logical row-major order, writes one CPU masked result and transfers it back. Unselected foils remain zero; unknown selected tokens still reject. Arbitrary native registration order and sparse/high token IDs are preserved, no dense token table or persistent derived map. Unusual values/dtypes/layouts/mappings retain reference conversion. Integer-only path; accelerator correctness/performance not measured.

## Captured physical tick metadata

`cognition/language/trace_capture.py`: construct the three typed padded tick/winning/grounded matrices directly from validated plain tuples; no per-row allocation/writes. The row ordering, -1 tick padding and False flag padding are unchanged. Invalid lengths/scalar types/overflow or >262144 padded cells use the original reference. No observer change, no fabricated event/tick, no physics or state writes. Exact native two-case cold-BPE receipt comparison includes full `FrozenReplayBatch` and receipt digests excluding only measured wall-clock time, strict zonal destination evidence, and exact original source SHA after both same-owner rollback transactions.

## CPU measurement and limits

PyTorch 2.16.0+cpu, 2 intra-op threads, contended shared cloud CPU. Alternating median timings in ms; do not aggregate ratios into a whole-organism/GPU speedup. Full `_prepare` uses a repeated synthetic captured-evidence fixture (2048 positions), not a new G3 capture. Each timed arm first checked exact equality.

| Isolated operation | Reference ms | Optimized ms | Speedup |
|---|---:|---:|---:|
| Repeated-small metadata hash, 128 nested synthetic zones, final retained patch, 8×3 | 232.74 | 181.62 | 1.28x |
| Actual tiny-runtime exported state hash, final retained patch, 8×3 | 156.90 | 123.76 | 1.27x |
| Actual `_runtime_digests` tiny core, preliminary patch, 6×1 | 63.40 | 61.42 | 1.03x |
| Native selected columns, 2048 IDs, 10×3 | 19.61 | 2.85 | 6.89x |
| Native selected columns, 2048×8 foil cells, 10×3 | 140.94 | 17.42 | 8.09x |
| Tick metadata, 32 positions, max4 ticks, 8×5 | 1.066 | 0.139 | 7.66x |
| Tick metadata, 2048 positions, max4 ticks, 8×5 | 163.61 | 21.46 | 7.62x |
| Tick metadata, 2048 positions, max16 ticks, 8×5 | 545.86 | 163.31 | 3.34x |
| Full `_prepare`, 2048 repeated captured fixture positions, 8×2 | 1389.85 | 1194.71 | 1.16x |

Absolute timings vary widely under contention; the small `_runtime_digests` improvement is **not** evidence of a meaningful end-to-end anchor speedup. No guarantee of language improvement, no new training mechanism, no weakening of state integrity. Same G3 source/state preflight, actual T4 profiling, and scientific acceptance gates remain required.

## Directed verification

First CPU suite: 57/57 tests (`test_wave31_trace_performance`, `test_trace_frozen_replay`, `test_trace_anchor`, `test_trainer_handoff`, `test_rfnl_rollback_repro`), including literal independent base-commit digest oracle (12 dtypes, scalars, empty/noncontiguous/large tensors, raw signed-zero and NaN payloads, typed keys/subclass/float distinctions, >4096 immutable-name memo bound, aliases, omission errors, mutation after hashing, real tiny runtime full/masked state bytes). Full frozen preparation compared with reference and state/capture unchanged. Additional 6/6 metadata and actual same-instance strict native capture receipt tests. The final patch discards the slower large-byte-view experiment; final regression recheck recorded separately.

Final retained-patch directed regression recheck: **33/33 passed** (`test_wave31_trace_performance.py`, `test_trace_anchor.py`), including actual complete native receipt parity and all raw byte/large-stride anchors.
