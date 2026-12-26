# Wave36: exact mixed-age wakeup batching and residency alias protection

Base `f0ff9fe`. CPU-only. No real G3, GPU, Kaggle, learned weight, clock definition or chemistry operation modified.

## Mixed-age batches

Wave35 optimized only a fully known simultaneous all-COLD, all-same-age wake. Wave36 retains that implementation and factors out its finite, independent canonical CPU snapshot guard. When same-age optimization does not apply, the actual `update_tiers` may group *known COLD tiles that will wake now* by their established elapsed `max(1, tick - sleep_tick)`. Groups of ≥8 tiles use the existing exact analytic ODE once/group. Contiguous tile runs use a slice; interleaved tiles gather explicit row-major neuron indices and split results back to the original tile. Non-group tiles execute original arithmetic. All assignments, version increments, observer-free local copies, `last_wakeup` publication, counters and order remain original. No plan survives the call, no tick skipping, no approximation or new learning.

Guards: class must be base hierarchy, ordinary int tick, known canonical metadata types, CPU FP32 contiguous non-grad snapshot and pending tensors; independent nonoverlapping physical storage ranges; finite snapshots and outputs; ≥8 tile groups and ≤65,536 neurons. No new path for GPU, aliases, nonfinite history, insufficient group sizes or subclasses. Known groups can coexist with unknown wake, quiet COLD or HOT tiles because their earlier writes touch disjoint slices. Read-only speculative arithmetic failure discards plan and restores the original scalar exception/publication ordering. HOT/WARM-only state exits planning immediately. Original same-age route is unchanged in behavior.

## Actual bug: overlapping external backing memory

`column_accelerator.resident_synapses` promised to reject distinct aliases before staging. It used only the starting pointer of each Storage, so separate `torch.frombuffer(raw, offset=0)` and `torch.frombuffer(raw, offset=4)` wrappers could overlap yet have different bases. Reproduced by loading historical base function: writing resident `a[1]=7` produced resident alias `b[0]==0`, but after exit host `b[0]==7`. During the lease the alias relationship was broken. Fix sorts unique backing storage ranges and rejects overlaps before any staged tensor publication. Identity-shared tensors still preserve identity; valid paths remain unchanged. CPU context test verifies rejection, exact original object restoration, host alias still functioning, and later valid lease with zero writes. GPU residency remains opt-in and unverified.

## Verification

151/151 CPU tests, 30 newly directed. Real `MinicolumnStateHierarchy.update_tiers` and `apply_pending_wakeup`: raw state tensor bytes including signed zero/NaN, scalar float telemetry bits, version-counter deltas across N512/1024/1025 with interleaved/contiguous ages, unknown and partial wake, mixed tiers, unequal and clamped elapsed times, alias and nonfinite fallback. Failure with invalid tau after an earlier HOT publication matches reference partial state. Actual externally clocked `CorticalColumn.step` N256 forced wake fixture exercised 16 interleaved tiles in two age groups and compares raw output bytes and complete native exported state SHA. This is an engineering fixture, not a G3 outcome. Existing Wave35, Wave13, multirate criticality, accelerator and projection regression tests included.

`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_wave36_perf_grouped_wakeup.py tests/test_wave35_perf_wakeup.py tests/test_v22_multirate_criticality.py tests/test_wave13_core.py tests/test_column_accelerator.py tests/test_column_reductions.py` (Torch 2.16.0+cpu; no CUDA).

## Timing, operation level only

Eight alternating reps ×16 calls, median of within-rep medians, reset owner tile metadata outside timed window. Control is the actual Wave35 same-age path retained, with grouped planning disabled. Shared-host contention materially changes even process timing; report only local condition-specific approximate speedup. This timing preceded a final early-exit move for HOT/WARM state, so HOT overhead is conservative. Raw wall and process CPU ms:

| N / mode | Wall old→new | CPU old→new | CPU ratio |
|---|---:|---:|---:|
|256 interleaved 2 groups|3.8169→2.06997|3.84070→2.07372|1.85×|
|256 contiguous 2 groups|5.09488→3.41497|5.30294→3.42003|1.55×|
|256 four age groups <8 each (no batching)|7.41981→8.27486|7.42496→8.12461|0.91×|
|256 HOT control|0.27002→0.24908|0.27141→0.26369|1.03×|
|1024 interleaved 2 groups|13.54547→8.60803|13.18056→8.61492|1.53×|
|1024 contiguous 2 groups|19.64404→7.76930|19.65240→7.77604|2.53×|
|1024 interleaved 4 groups|7.28209→5.57245|7.28945→5.57880|1.31×|
|1024 partial activity|2.87469→1.70965|2.87916→1.71239|1.68×|
|1024 HOT control|0.48880→0.47185|0.49026→0.47336|1.04×|
|1025 interleaved 2 groups|5.40580→3.44677|5.41330→3.44964|1.57×|
|1025 contiguous 2 groups|5.19244→2.25147|5.19886→2.25531|2.31×|
|1025 four groups|4.27870→2.24448|4.30347→2.25457|1.91×|
|1025 HOT control|0.29769→0.31976|0.29865→0.32121|0.93×|

Fallback-no-group penalty at N256 four-age test is retained as negative. HOT controls inconsistent; no established speedup there. Same-age and small partial control were noisy and no separate claim made. 64 same-tick wake tiles can become 2–4 analytic evaluations if their age distribution supports it; mixed age density and actual wake frequency determine realized benefit. No whole-organism acceleration estimate or GPU performance claim.

## Research candidates, not activated

- [Merge-based GPU SpMM design principles](https://arxiv.org/abs/1803.08601) combine work partitioning across irregular row boundaries with coalesced row-major dense output access. [Adaptive workload balancing and parallel reduction](https://arxiv.org/abs/2106.16064) adds segmented SIMD reductions and shared-memory staging for sparse rows. The useful Lane1 distinction: build a partition from active tile row counts, not assume a global sparse density determines speed. However these reductions change grouping, so native bitwise FP32 requires checking against actual ordered dot reference or keeping external-only approximations. For fixed 1024 neurons and 32×32 tile blocks, a row of 32 possible tiles at density 0.1 has expected 3.2 active blocks but heterogeneous biological connectivity may have much heavier rows. Log p50/p95/max row occupancy, contiguous spans, active spike × tile overlap, and duplicate target incidence; choose measured CSR/BSR/dense routes. No topology change to gain sparsity.
- [MERBIT 2026](https://arxiv.org/abs/2605.07391) proposes reusable merge-path partitions encoded in compact bit-field descriptors for iterative SpMV. Candidate for immutable external frozen traces only initially. Native evolving masks and scaffold need exact invalidation; a version is not a content certificate if external NumPy or `.data` writes bypass it. The resident alias defect illustrates why owner identity alone is insufficient. To qualify, check geometry bytes, unique index order and sorted permutation, invalidation from loading/restoring/rebinding and external writes; compare actual materialized dot/credit outputs and state hashes, not just numerical tolerance. No mutable-weight cache introduced.
- [NVIDIA constant-time CUDA graph launch measurements](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/) concern Ampere RTX3060, not T4. Do not extrapolate their near-constant repeat launches to Turing. NVIDIA [Nsight Systems overhead guide](https://developer.nvidia.com/blog/understanding-the-visualization-of-overhead-and-latency-in-nsight-systems/) separates enqueue latency, CPU overhead and synchronization. Future preflight may profile actual batches of 64 tile reductions, scalar host sync sites, CPU dispatch and graph-safe pure arithmetic independently. A large launch-to-execution delay can indicate queued useful work, not overhead; use CUDA events for GPU time and wall-clock for complete path. Exact G3 before/after state and protected output required prior to activation. Grouped CPU optimization has no GPU branch.
