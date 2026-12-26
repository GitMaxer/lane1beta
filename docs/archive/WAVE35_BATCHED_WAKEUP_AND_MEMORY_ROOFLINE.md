# Wave35: simultaneous wakeup without changing the physical clock

Base `179baf4`. No GPU/G3/Kaggle/checkpoint, learned weights, or chemistry changes.

## Exact CPU optimization

`MinicolumnStateHierarchy.update_tiers` repeatedly evaluates the same analytic linear ODE in each 16-neuron tile. If every tile is COLD, opens at this tick, has known conductances and was stored on the same tick, the exponent coefficients and elementwise calculation are identical across tiles. A bounded local batch evaluates them once using the existing `exact_lazy_propagate`, then the original loop performs all per-tile assignments, telemetry, last-wakeup clones, counters, and version increments unchanged. No cache survives the call, no physical ticks skipped, no extra learning. This reduces 64 ODE invocations to one for N=1024, not the physical work performed by the neuron state owner. Other groups deliberately remain on scalar tiles.

Activation is conservative: 8+ tiles, ≤65,536 neurons, ordinary CPU FP32 contiguous non-grad tensors, canonical metadata shape/dtype, full simultaneous known same-age wake condition; no subclass/instance override; finite snapshots and output; storage ranges must be nonoverlapping (even different external Storage objects can overlap). Nonfinite historical state, unknown conductances, partial activity, mixed ages, unusual layouts, overlapping aliases and GPU use original path. Signed-zero arithmetic tests retain original bytes. Dense batch temporary memory bounded. `last_wakeup` still updated in original order; no bulk metadata mutations.

## Verification

126/126 CPU tests passed (49 newly directed checks). Actual `update_tiers` and `apply_pending_wakeup` compared with scalar fallback, all state tensors raw bytes including signed zero and NaN payloads, telemetry scalar float bits, owner version deltas. N64/128/1023/1024/1025/513, tile sizes 16/7; ordinary, signed-zero, nonfinite, different sleep clocks, missing conductances, partial wake, alias and overlapping externally backed storage. Actual `CorticalColumn.step` N128 forced-wake engineering fixture observed batched route, exact output bytes and complete exported runtime SHA vs scalar fallback. The forced low threshold exists only in the test. The tests do not establish native G3 frequency or speed benefit.

Commands: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_wave35_perf_wakeup.py tests/test_v22_multirate_criticality.py tests/test_wave13_core.py tests/test_wave33_perf_synapse.py` (Torch 2.16.0+cpu). No GPU.

### Timing

Whole `update_tiers` call, actual independent owner, each repetition resets only metadata outside timed window; one real wake per call. 10 alternating reps ×24 calls, median of within-rep medians, CPU process time and wall independently. First run used finite guards and independent storage-pointer check, before strengthening to range-overlap verification.

| N / condition | wall old→new ms | CPU old→new ms | CPU ratio |
|---|---:|---:|---:|
|128 synchronous wake|0.72902→0.49813|0.73052→0.49934|1.46×|
|128 HOT control|0.12362→0.12736|0.12390→0.12762|0.97×|
|1024 synchronous wake|5.34852→2.26759|5.35427→2.27145|2.36×|
|1024 HOT control|0.35902→0.36945|0.35995→0.37057|0.97×|
|1025 synchronous wake|5.54163→2.32986|5.54876→2.33422|2.38×|
|1025 HOT control|0.30457→0.29116|0.30590→0.29213|1.05×|

Final range-overlap guard run, 8 alternating reps ×20 calls, heavily contended shared host: N1024 wake wall 53.0463→13.25111 ms, process 40.24092→12.86105 ms; N1025 wake wall 20.48168→4.63811 ms, process 19.22857→4.64910 ms. HOT control N1024 CPU .60205→.59674, N1025 .62344→.63450. Severe timing variability (even process CPU affected) disqualifies universal acceleration claims, so report conservative first-run 2.36× narrow speedup, with second run showing final guard still beneficial. No whole-organism acceleration estimate or memory savings claim. If synchronous wake occupies fraction f of total execution time, Amdahl limit is `1/(1-f+f/2.36)` (f=1% →1.006×; f=10% →1.061×). Measure f before pursuing wider complexity.

## Primary-source research: T4 latency and sparse event representation

- [NVIDIA T4 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf) lists Turing, 16 GB GDDR6, 300 GB/s, PCIe Gen3×16 and FP16/FP32 mixed compute 65 TFLOPS. One N=1024 FP32 dense matrix per 16 zones =64 MiB. Lower bound for one read+write of that matrix family is 128 MiB / 300 GB/s ≈0.447 ms even before synchronization or arithmetic. One-way PCIe at theoretical ~16 GB/s is ≈4.2 ms for 64 MiB; never stage full reservoirs through host each tick merely to avoid GPU reduction. Profile actual traffic with Nsight, transfer count and CUDA events before claiming savings.
- [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) explains transfer batching, coalescing, effective bandwidth. For current `update_tiers` full delay wake, three `max().item()` conductance reads ×64 tiles = 192 host read sites; possible **future** GPU branch packs three tile-wise maxima into 768 bytes plus metadata, performs one host transfer, still writes receipts in original order. Must demonstrate raw-bit signed-zero, NaN and reduction tie semantics and compare actual CUDA state on same checkpoint. No GPU change here. Packed metadata doesn't justify replacing 64 per-tile writes with one, because that would change `_version` fingerprints.
- [GeNN code generation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4703976/) and [GPU cortical model simulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC6299048/) show sparse atomic traffic and uncoalesced accesses can lose to dense despite fewer operations, and bidirectional plasticity may require secondary column-major index. At N=1024, 10% connectivity ~104,858 weights; float32 values+int32 column indices +1025 row offsets ≈0.804 MiB vs 4 MiB dense. A second adjacency index costs ≈0.404 MiB, before per-synapse traces/weights/resource/eligibility. For one stable bitmask only, 1024² bits =128 KiB, but heterogeneous learned weights remain required. Avoid procedural re-generation of learned connectivity; tie sparse plan validity to complete mask/scaffold and version topology, and never cache mutable values. Actual performance matrix: density {1,5,10,20,50,100}%, active fraction independently, pre/post direction, contiguous/strided, learned vs frozen; compare ordered exact arithmetic and duplicates. Numerically deterministic atomic-free segmented reduction is not automatically byte-equal to dense BLAS.
- [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) and [CUDA graph trees](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html): graph replay depends on fixed allocations/shape/control and prohibits host synchronization. Native cold BPE prep, rollback ownership changes, truth/learning branches and sampled sparse shape are graph-unsafe. Consider tiny pure kernels only with long-lived staging inputs and explicit read/write receipts, not entire living tick. Graph memory pools can raise VRAM and retain invalid pointers; use bounded graphs and explicit generation invalidation. Retain eager reference and prove exact state after repeated same-organism calls. T4 GPU is not used in Wave35.
