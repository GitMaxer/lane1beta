# Exact private rollback: bounded CPU readinto probe (P1 runtime)

28 Dec 2026. **Research-only; source pinned at
`4aa429014f4a06ddc96b5140081389e98d477b6b`. No default activation.**
Main, native runtime and checkpoint formats unchanged. This branch is a
continuation of [the optimization roadmap](https://github.com/GitMaxer/lane1beta/blob/3483767735bd49e0edbdc2531bdf9b4c806b11c3/reports/research/optimization_research_20261228_1h/NOTES.md).

**Итог:** проверенный на CPU прототип *редкого* пути rollback: 14/14 прямых
тестов, 10/10 нативных исходов на каждой независимой повторной серии
(8 восстановлений/чистых выходов и 2 предписанных отказа), плюс 2/2
транзакции ошибки checkpoint. На реальном временном массиве нативного W
размером 8,454,144 B пик **Python allocator** уменьшен примерно вдвое.
Устойчивого ускорения даже этого отдельного пути нет; не активировать.
Обычная генерация этот repair path не вызывает. GPU не доступен,
нейроморфный перенос отложен.

## Exact source seam and conservative scope

Pinned `ziwago/organism/flat.py` Git blob
`7d4d69a8e5e44d7882ed2fc177b017af73b5f449`, SHA256
`65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30`.
The actual private `_restore_runtime_tensor_backup` prevalidates the
entire tensor's chunk hashes, rewinds, checks each chunk again immediately
before its restore copy, and independently reads back the copied bytes.
It currently uses `bytearray(stream.read(byte_count))`; constructing
immutable bytes and then a mutable bytearray entails avoidable allocation
on the private CPU repair path.

`bounded_readinto.py` gives one detached candidate, not an installed
runtime hook. It reuses one private bytearray, sized to the **maximum
actual logical chunk** (at most the existing 8 MiB limit), and reads via
`stream.readinto(memoryview(buffer)[:n])`. Both passes are retained:
exact length, original stored SHA256 (not computed on untrusted backup
read alone), whole count before writes, per-chunk recheck and independent
native post-copy byte comparison. The native chunk iterator and
`tensor.copy_` version event per chunk remain unchanged. The source view
is discarded before reusing the buffer after synchronous CPU copy/readback.
No public checkpoint, codec, strict-content admission, RNG snapshot,
external cache lease, owner identity, version guard, or error/rollback
policy changed.

Non-CPU, empty, unusual tensor types/layouts, conjugate/negative views,
or rows larger than the cap use **original stock** (not a claim that the
stock fallback itself is always bounded). Native overlapping copy failures
are not hidden. Tests use conventional synchronous eager Torch CPU and
regular files; this does not establish safety for an ambient dispatch
observer which retains transient source views, asynchronous transfer or
custom/hostile streams. A production review would have to prove those
ownership/lifetime conditions or fall back. The candidate itself has no
outer owner/clock authority: the actual unchanged transaction owns the
repair seam, cache and diagnostic artifact. No target may be accepted
on first-pass damage; if damage occurs between passes, earlier verified
chunks may have been restored, just like stock. Do not describe that
failure as atomic or repaired.

## Actual correctness and refusals

`tests.log`: 14/14 standalone in-memory conformance tests. Both arms use
the actual pinned stock logical chunk iterator; stream doubles are only
for deterministic I/O faults and count evidence, not actual disk evidence.

- Exact bytes and version increments: contiguous short final chunk, transposed
  layout, scalar, int64, arbitrary FP32 NaN payload, signed zero, infinity.
  Exactly two full passes, original stock read lengths reproduced, one
  candidate buffer identity; positive cap and oversize noncontiguous fallback.
- Missing/excess/wrong digest and shape/dtype, late corruption/truncation on
  first pass: reject before any destination write. Short `readinto` rejects
  without stale or zero-filled bytes. Second-pass tamper: stock/candidate
  both reject after earlier verified chunk copy, same resulting bytes/version.
- Expanded alias copy failure matches stock; post-copy byte verification
  refusal remains. No fallback suppresses malformed metadata.

`native_probe.py`: actual temporary disk and private restorer seam, within
the pinned `test_v19_spiking_language.tiny_core` fixture. Fresh actual
integrated native 2×32 cortical owner, SLL projector **516×600**, 1,238,400
bytes (large alias admitted by the actual snapshot), fixed seed 71. Fixture
tokenizer is intentionally small/synthetic; no trained model or real BPE
language inference. No saved user state, master files, GPU or language
quality claims. All artifacts were disposable inside a fresh cloud temp
directory; native corruption-retained backups were verified while alive and
the experiment then cleaned up its own directory.

Both stock and candidate went through these actual paired native
`evaluation_context(strict_content=True)` cases, including real owner
snapshots and induced RNG advancement:

| Condition | Stock / readinto, first and repeated run |
|---|---|
| Clean strict cache hit | Exact complete runtime restore; **zero** repair seam calls. |
| Versioned actual bank change | Exactly one repair of the actual bank, original mutation-abort error, whole-owner SHA restored. |
| Raw `.data` write with unchanged version | Existing strict content SHA catches it; exact actual bank recovery, original abort and same whole-owner SHA. |
| Mutation + owner attribute rebind + cache hit | Exact prior source and live bank bytes and full runtime SHA; original abort. |
| Deliberately corrupted cached before-image | Both refuse source repair before runtime restore; actual bank left at identical mutated SHA, artifact retained, cache invalidated. Raw failed whole-owner digests differ; **no** full-state parity or successful rollback claimed in this refusing case. No full field-difference audit. |

Separate actual `_checkpoint_restore_transaction` failure with deliberate
exception (no public checkpoint load or file): both arms repaired one actual
bank, restored the whole owner including RNG represented in native export and
rethrew the intentional exception. 2/2 both series. No private source
checkpoint was opened. Testing a real native transaction on a tiny controlled
fixture is not evidence on an actual trained full-size owner.

Whole-anchor SHA of successful native cases is
`8cc4ae872e144667e4d5f6ebe71ff54f444bccb3e10010ab77356f4c82f1fadc`
in both recorded runs. Raw receipts `native_case` and `checkpoint_case`
preserve every observed hash/outcome and count. The explicitly unsuccessful
corruption cases (2 per run) are not counted as successful restores.

## Warm private repair only — no stable speed admission

Actual copied projector from fresh native fixture, **516×4096** FP32,
8,454,144 B, 2 logical chunks (8 MiB cap), written by real stock
`_write_runtime_tensor_backups` to a new regular temporary file. Native
owner not itself mutated during this private timing. One warm-up per mode,
then 7 same-target paired timed repairs in alternating arm order. Reset
outside timed boundary; exact restored SHA and version count verify every
trial. Timing includes both verified reads, copy and independent native
readback; excludes backup creation, full strict evaluation/graph restore,
assertions, digest receipt production, and initial file/cache cold start.
Separate `tracemalloc` sample includes Python allocations only, **not**
RSS, Torch storage, process memory, kernel cache, or peak whole-owner memory.

| Separate series (same fixture/seed, not independent samples) | Stock median ms | Readinto median ms | Median paired time reduction | Worst paired time reduction | Python allocator peak stock / readinto bytes |
|---|---:|---:|---:|---:|---:|
| Initial v1 | 17.588 | 16.638 | +8.658% | −7.525% | 16,782,610 / 8,395,131 |
| Corrected v2 | 15.071 | 14.203 | +6.094% | −5.768% | 16,782,610 / 8,394,939 |

14/14 timed repairs in each series exact, no pooled speed claim. In v2,
actual unchanged *producing* owner before and after timing hash matched
`370af0765cec1313adb8a056c17d8d3bb70fa6c788cf398ff11bb6472b97ffe0`.
Both series give ~49.98% reduction of traced Python allocator peak in this
particular isolated helper; no inference to measured RSS or full Flat.
Some paired readinto calls are slower; no robust >=10% time-reduction
admission even in this narrow favorable local workload. A correct
read-only evaluation has no repair calls at all (actual clean-cache rows).
No normal generation/training speedup claimed, no runtime port.

**Instrumentation correction:** initial run's
`native_owner_sha_before` benchmark field was computed *after* timing;
it was a post-only witness, not a paired source-owner verification.
Preserved initial source `native_probe_v1.py.txt` and exact raw results
`receipts_v1.jsonl`. Final `native_probe.py` measures actual before and
after and requires equality, repeats full proof and timing without retuning
or pooling. Final `receipts_v2.jsonl` exit0. All candidate arithmetic,
guards and timing boundaries unchanged; only the additional before/after
owner witness corrected. In all actual transaction cases v1/v2 already
had paired owner anchors; no change to valid evidence there.

## Reproduce

From the exact pinned checkout or descendant with identical native
`ziwago/`, `training/`, trainer and fixture blobs:
```bash
P=reports/research/native_validation_roadmap/runtime
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH="$PWD:$PWD/tests:$PWD/$P" python "$P/test_bounded_readinto.py"
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH="$PWD:$PWD/tests:$PWD/$P" python "$P/native_probe.py"
```
Actual Python 3.12.16 and Torch 2.16.0+cpu; cloud one thread. In-memory
suite requires no write access. Native probe needs a disposable writable
temporary path; stock and candidate both use fresh regular files. In the
initial read-only sandbox there was no usable temporary directory, so no
disk result was asserted until a bounded disposable temp-file execution
was explicitly admitted. On a user Windows box follow AGENTS resource
limits, not the cloud procedure. No mandatory external dependencies added.
Never run with assertions disabled.

## Not solved / next

[GPU qualification inventory](GPU_QUALIFICATION.md) records independent
remaining CUDA/2-AG/SLL/graphs/telemetry and mixed snapshot selection
gates. No CUDA runtime or compatible GPU in the test environment.
Do not confuse the narrow Python buffer win on rare repair with a
scientifically useful normal workload. Before any integration, repeat on
exact deployment geometry, inspect actual large-tensor repair frequency
and end-to-end/RSS, prove observer/ownership/alias conditions and retain
all current strict guards. Prior codec negative result remains unchanged;
no new compression or total snapshot memory policy introduced.

## Artifact SHA256

- `bounded_readinto.py`: `b9cd7c0a710899aa5bb3a399aaaca979d17ba4da08d792fa076cc1d96bc8ff70`
- `test_bounded_readinto.py`: `abb0eb392bdb26b7f866ebc978d170dec7f6181091deca8943ac41e95007afce`
- `native_probe.py`: `4c00349c3ed5aed8e57c6399a4bc9a503a0b9297dec051a2ae241171e3be056e`
- `native_probe_v1.py.txt`: `a62437050a8252513dadac735b4d9da333c6af23ff0b8fb46d4450ed5be897e0`
- `receipts_v1.jsonl`: `c638ed8b4265f7e5f0cb45466d2f3f56ba94f07d458f4aaa25c87385b49abab8`
- `receipts_v2.jsonl`: `8c4b3d8ac39f1d1d27e22e9c646d7f3b6197b03bfd328b2f2b2503c98e942f72`
- `tests.log`: `8bcd85c03125e4f5168eb61bfd043ac7f34626092b2ef7d165830a0b6209fefa`
- `GPU_QUALIFICATION.md`: `76f73510f761f952af7c084143e146f8d62a1b8e801bdbf1194f8f51607036e4`
