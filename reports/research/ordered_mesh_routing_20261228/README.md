# Detached ordered reverse-index Mesh routing (P1) — CPU qualification

28 Dec 2026. **No runtime change, no enabling flags, no checkpoint, no CUDA**. Parent source `66bd740a94804974921c4d4e96e6f6cfeeb805ce`; `ziwago/cortex/moe_cortex.py` Git blob `8690738c5bd0667d8a13f23a9f4ca4b4592d9779`, SHA256 `e9be382b084c3362a0b91b920e80ef766a634adf9f653e3f12063db665a2c7d9`. Implements one bounded candidate from [Optimization notes, P1](https://github.com/GitMaxer/lane1beta/blob/3483767735bd49e0edbdc2531bdf9b4c806b11c3/reports/research/optimization_research_20261228_1h/NOTES.md).

**Decision: CPU exact in tested scope, decisively slower. Keep stock.** The new implementation is *only* a CPU laboratory reference for possible future single-thread-per-destination GPU kernels, not an optimization ready for native execution.

## What was implemented

The stock function `_project_zonal_events` forms all FP32 products and uses `scatter_add_`. Its existing sparse CPU path is B≥4 and not applicable to B1. The candidate builds a one-time destination CSR from actual target slots: global original ordinal `(zone*P+source)*K+slot`; destination `zone*P+target`. Stable ordering preserves *every* original slot including repeats. Stores int32 offsets and ordinal IDs as immutable bytes only, no duplicate/detached W or permanent cache. During projection the CPU rank-layer gather applies one FP32 multiplication, then one separately-rounded FP32 addition per incoming slot, starting from +0. Distinct destinations can advance together; a destination always accumulates in ascending original ordinal order. No FMA, parallel tree reductions, sparse event drops, hidden clamps or approximation.

Counts + cumulative offsets and one integer stable sort at preparation only. A truly linear counts/prefix/fill GPU preparation was not implemented, nor is sorting complexity asserted. The prototype explicitly refuses outside contiguous detached B1 CPU FP32 inputs, normal nonnegative finite weights, finite spikes, valid long target map, native K and default dtype. Finite negative spikes clamp as stock, signed zero isn't removed. Finite arithmetic overflow is a measured separate control, not an accepted full-native operating condition. Raw topology SHA, tensor identity, version and shape guard every checked call. Edits via regular writer (version mismatch) and storage alias bypass (byte mismatch) are rejected. Replacement/restore requires repreparation; after tested restore even unchanged map bytes had replaced owner and old plan refused. The exact target object scope is **not** a durable authenticated whole-organism lease. Source/dtype/device migrations not admitted. No persistent owner cache, no concurrency assumptions or changes to native `learn`, recurrence, eligibility, timing, physiology, or readout. A future dispatch must validate *before* owner mutation or fall back exactly; this standalone experimental seam explicitly raises outside scope.

## Reproduction

Pinned checkout (public repository sources only), pre-existing Python, Torch and NumPy:
```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH=$PWD python -m unittest discover -s reports/research/ordered_mesh_routing_20261228 -p 'test_*.py' -v
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH=$PWD python reports/research/ordered_mesh_routing_20261228/ordered_mesh_probe.py > receipts.jsonl
```
For a separate public deterministic-mode arm on a writable test environment, add `--deterministic`; see limitation below. The CPU runs here compiled these exact report files in memory from the read-only pinned checkout (no edits to the checkout). Python 3.12.16; Torch 2.16.0+cpu; NumPy 2.3.5; Linux x86_64; one Torch thread for benchmark. Test environment explicitly had no CUDA. `tests.log` and `receipts.jsonl` provide unaggregated committed final test and benchmark receipts. Re-run timings will vary on shared host.

## Numerical qualification

- **11/11 standalone unittest cases passed**, including 12 seed/rate small-fixture checks (negative inputs included), ordinary native-topology B1 4×256 and 16×1024, each original slot independently checked, duplicate targets, signed-zero/subnormal, finite overflow, invalid target, negative/nonfinite weights/spikes, unsupported dtype/stride/geometry, target replacement/version/byte edits, changed and replaced dynamic weights, tie resolution, whole Mesh parity and rollback. CPU default stock compared on 1 and 2 threads. No skipped test in final suite.
- Benchmark ordinary density panel **12/12** byte-identical across stock, stable ordered candidate and independent literal source-major serial FP32 oracle. Adversarial positive collision 2^24,1,1 produces 16,777,216 in stock/ordered/oracle and 16,777,218 in reversed traversal. This establishes that sorting followed by an arbitrary reduction is insufficient.
- Adversarial duplicate/signed-zero/subnormal and finite-operand overflow matched raw stock/oracle; overflow nonfinite output is labeled. Stock dense zero-input × NaN weight propagated one NaN destination; candidate explicitly refused. It does NOT claim parity for NaN payloads, malformed indices, or unusual tensors, and never silently discards them.
- Full equal-zone tie fixture retained stock's first-zone winner; all actual pattern fields and exported Mesh state SHA matched each tick. Separate recurrent scatter remains native in both arms. Scoped `unittest.mock.patch` restored stock symbol; no runtime source change.

**Actual native cortical route evidence, not generated spikes**: fresh `SparselyGatedCorticalMoE(4,256,64)`, real legacy `step` with `learn=False`, simple externally presented constant vectors at 0.4/0.8/1.2 amplitudes, no trained weights/master, no integrated physiology context. Captured original actual `ZoneEventFrame.spikes_by_zone`, zone weights, active zones, tick, prediction errors and observed result, alternating eligibility capture OFF/ON. Run actual observed frames again on two isolated same-map Mesh copies; stock replay agrees with actual source frame, ordered replay agrees with stock for activity, winner, final source, optional eligibility and every returned field. Complete exported Mesh SHA identical every tick; final SHA identical to producing native cortex's actual Mesh. Both isolated Mesh pre-state restored exactly via existing export/load path; restored targets replaced and old plan rejected; explicit new plan preparation. This is native *Cortex/Mesh* evidence, not a full Flat, language, physical chemistry, SLL, G3, GPU or whole-organism restoration qualification.

| Seed | Telemetry | Real ticks | Source-eventful | Fresh final-source ticks | Source nonzeros | Fresh / rec / silent destinations (sum across ticks) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 71 | OFF | 8 | 4/8 | 4/8 | 1259 | 768 / 1024 / 256 |
| 71 | ON | 8 | 4/8 | 4/8 | 1259 | 768 / 1024 / 256 |
| 97 | ON | 8 | 4/8 | 4/8 | 1254 | 760 / 1032 / 256 |

Total 24 matched observed native ticks, 12/24 source-eventful and 12/24 fresh-source; 2 independent seed configurations (OFF/ON seed71 shared, not independent evidence). All 24 byte-identical projection comparisons and replay outputs; all three isolated restore checks exact. Captured trace raw source/destination hashes, per-tick route IDs/weights/counts and final state digests in unaggregated receipt, replayable from public deterministic fixture generator. No original user content or checkpoint in receipts.

An early attempt to enable the *public* `torch.use_deterministic_algorithms(True)` encountered `FileNotFoundError: No usable temporary directory` during Torch Inductor import in read-only environment; subsequent reset encountered duplicate cache registration. This optional control is **not qualified** and was removed from the final default test suite, not counted as passed. A standalone `--deterministic` option remains for a writable environment. CPU default and 1/2-thread controls above genuinely passed; no workaround changed native policy.

## CPU timing — negative

All isolated projection wall-time medians in **microseconds per call**, 7 alternating/rotated blocks ×25 calls following warmup, shared host. Separate one-time preparation 7 blocks ×4 calls. Core-only omits validation/digest (not an admissible unguarded runtime route). Guarded includes byte hash/version/finite checks plus candidate. Times do not include full Cortex/Mesh, nor represent speed or energy on GPU.

| Mesh Z×P | Actual % nonzero | Stock dense | Ordered core only | Guarded ordered | Guarded / stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4×256 | 0.00 | 19.03 | 160.97 | 201.55 | 10.59× |
| 4×256 | 0.10 | 13.60 | 143.63 | 161.99 | 11.91× |
| 4×256 | 0.98 | 13.75 | 183.02 | 158.39 | 11.52× |
| 4×256 | 1.95 | 14.17 | 132.69 | 182.14 | 12.85× |
| 4×256 | 9.96 | 12.47 | 124.95 | 153.20 | 12.29× |
| 4×256 | 100.00 | 12.93 | 119.28 | 148.10 | 11.46× |
| 16×1024 | 0.00 | 73.16 | 624.16 | 885.87 | 12.11× |
| 16×1024 | 0.10 | 77.67 | 598.25 | 965.16 | 12.43× |
| 16×1024 | 1.00 | 83.15 | 624.63 | 1158.00 | 13.93× |
| 16×1024 | 2.00 | 73.60 | 599.48 | 969.12 | 13.17× |
| 16×1024 | 10.00 | 73.53 | 712.84 | 955.93 | 13.00× |
| 16×1024 | 100.00 | 79.13 | 621.61 | 972.02 | 12.28× |

Native-initialized 4×256 prep median 94.06 µs, max incoming degree 14, p99=9, 13 empty destinations, 20,484 B compact CSR (20 KiB + 4 B). Native-initialized 16×1024 prep 3,240.39 µs, max degree 13, p99=9, 269 empty destinations, mean degree 4. Compact CSR 327,684 B = 320 KiB + 4 B; native targets 524,288 B (=512 KiB), conceptual old FP32 source-products buffer 262,144 B (=256 KiB); this is payload arithmetic only. Python/NumPy temporary and allocation overhead excluded; no claim of net memory reduction. A first independent initial run likewise found no CPU benefit (not pooled with final raw measurements).

**Hot contention negative**: artificially all 256 slots to one destination, 1×64 K4, 10% requested activity, stock 8.02 µs vs guarded sequential 1,764.68 µs. Equal input/result bits but CPU rank-layer implementation serializes the whole hot segment. Ordinary low-degree topology is far from this control. A prepared CPU plan never amortizes against faster stock per-call time; no break-even in this panel.

## What remains for GPU

GPU single CUDA thread per destination (or CPU C/C++ loop) could execute a CSR segment directly without rank-layer NumPy overhead, dynamic full-products matrix, per-tick sort or atomic destination collision. For the actual 16×1024 geometry, p99 9 and max 13 are a plausible small serial loop, but occupancy, memory gather coalescing, long-tail work and topology plan traffic need measurement. No real CUDA available; no measured GPU speed, stable serial equality to historical CUDA atomic scatter, CUDA compatibility, energy or full-vocabulary quality. Fixed ordinal CPU oracle is not a guarantee of matching every historical CUDA execution order. On T4/GTX1660Ti or another approved same-device GPU: test explicit rounded multiply/add, deterministic PyTorch stock separately, repeat ordinary stock and candidate, compare all actual per-tick fields and thresholds; benchmark both guarded/plan cold/warm, actual projection share and whole Mesh/Flat with native phase/receipt gates. Keep distinct recurrent scatter and do not infer sparse behavior there. Only consider integration after exact actual owner, physics, final sources, eligibility and independent learned content+EOS gates and demonstrable end-to-end benefit.

**No full CI invoked for this research-only branch; no production claim.** Main, canonical documentation, other research branches and master weights unchanged.
