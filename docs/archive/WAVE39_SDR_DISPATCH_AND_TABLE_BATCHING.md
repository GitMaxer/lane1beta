# Wave39: hashed SDR dispatch and bounded read-only projection experiment

Base `b61426432de6c59a54c5c2c787018db81c063d2b`. CPU evidence only. No official trainer, learned weights, native clocks, actual G3, GPU, or checkpoint modified. Native `project_token_to_cortex` deliberately retained historical implementation.

## Active path optimization and exact reliability fix

`HashedCorticalSDREncoder.encode_tokens` formerly calculated winner synaptic channel IDs `(phase_key + top_local_idx * 5) % d_micro` even when `learn=False`, although only the following local Hebbian update uses them. Move these three integer tensor operations into the learning branch. Winner selection, bins, SDR scatter, token address mapping, learn=True credit operation and ordering are unchanged. No cache or persisted field. This removes unused work, not physical computation or any learning.

`CompositionalVSABPEEncoder.decompose_to_base_tokens` previously had no cycle detection; malformed/custom BPE child mapping `3 -> 3` or `3 -> 4 -> 3` causes an unbounded walk. Standard descending token-ID edges prove acyclicity without path tracking. If a non-descending child is encountered, restart from root with iterative active-path DFS. This detects a cycle and raises explicit `ValueError`, but preserves valid custom non-topologically-numbered DAGs, repeated subtrees and left-right leaf order. No global dedup, no reinterpretation of unresolved leaves. Actual `encode_token_id` tests exercise both cyclic mappings and valid DAG. Existing Wave37 collision-orbit safeguards remain.

## Read-only batch compiler experiment, opt-in only

`compile_cortical_table(..., batched_projection=True)` is a bounded CPU experiment. It retains each token's original sorted unique bin indices and groups only consecutive homogeneous rows of expected active-count width into a max 64-row batch. Gather `[d_out,B,K]`, sum along the same final K axis, then publish rows in original order. Canonical finite contiguous CPU FP32 projector, bounded `d_out≤1024`, `K≤128`; incompatible layouts, nonfinite weights and different active counts retain scalar compiler path. No persistent flag or cache. Default flag False executes original per-row loop. Native projection and official trainer unchanged. Although all tested bytes agree, tensor backend reduction choices can differ with shape; not enabled by default based on performance or portable bitwise guarantee. Maximum temporary bound 64×1024×128 FP32 ~32 MiB; ordinary d_out64/K40/64 rows ~640 KiB. Smaller chunks may be more cache-friendly.

Rejected native direct sorted-unique projection: local prototype without guard 50.6→36.65 µs process CPU at known base bin vector, but guarded actual token projection 62.91→59.52 µs base (1.06×), composed ids varied 701.97→624.70, 613.04→603.98, 444.79→461.94 µs. Small/noisy gains and regression do not justify bypassing existing dense scatter/nonzero path. Direct projection changes absent from final patch.

## Verification

86/86 related CPU tests passed, including 16 newly directed; explicitly deselected pre-existing absent `results/corpus_05.json` test (documented Wave37). Historical hashed encoder function copied verbatim from base as comparison. Inference and learn=True B1/4/64/256, 3 repeated calls each, exact SDR bytes, complete exported runtime SHA, micro-weight version increments. Read-only compiler compares default and opt-in raw FP32 table bytes for mixed base/composed/unresolved BPE IDs, generator input, >64 rows, empty input, high dynamic range, signed zero, nonfinite fallback, duplicate addresses, strided projector; state SHA unchanged. Explicit test verifies default does not batch and opt-in groups [64,4]. Cycle tests actual native encode with same-state failure and valid repeated nonmonotonic DAG. Torch 2.16.0+cpu, 2 threads.

`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_wave39_perf_sdr.py tests/test_wave37_perf_vsa.py tests/test_v24_sensory_i16_regressions.py tests/test_v22_learning_sdr_dendrite.py tests/test_information_probe.py -k 'not test_data_document_and_window_disjoint'`

## Timings

Shared-host severe contention; process CPU and elapsed wall independently recorded. Hash encoder 100 per-call alternating pairs, ms/call, historical source vs actual new code:

| Batch | Process old→new | Wall old→new | CPU ratio |
|---|---:|---:|---:|
|1|.17344→.16567|.17415→.16469|1.05×|
|8|.26285→.23333|.26450→.23448|1.13×|
|64|3.22450→1.69135|1.83075→1.08987|1.91× (contended)|
|256|30.74937→25.80177|14.98409→13.80461|1.19× (contended)|

Only claim the deterministic reduction of three unused operations and modest small-batch evidence. Larger measurements fluctuate; not end-to-end organism performance. No GPU measurements.

Final table compiler comparison (8 alternating repeats, ordinary synthetic base/composed token fixture, process/wall ms per whole table):

| Row count / type | Process old→new | Wall old→new |
|---|---:|---:|
|16 base|10.592→44.857|7.804→29.200|
|16 composed|81.780→160.172|45.463→93.349|
|64 base|38.743→108.110|22.346→68.174|
|64 composed|58.317→58.497|30.314→29.801|
|128 base|17.910→36.663|8.651→18.012|
|128 composed|102.891→107.297|57.585→54.496|
|256 base|22.094→16.471|11.087→8.550|
|256 composed|274.284→315.356|223.987→179.787|

Initial prototype with precomputed fallback tag had apparently favorable speed (e.g. 64 base CPU 16.334→6.967 ms), but was not equal setup and timing was unstable. Final opt-in includes finite projector validation and actual equal call setup; mostly no improvement, some substantial regressions. Keep default scalar. No positive end-to-end table speed claim. In a stable environment, measure full vocab distribution, chunk size and cache/memory traffic rather than extrapolate from a repeated tiny vocabulary.

## New primary research: exact reductions as a qualification problem

- [PyTorch numerical accuracy](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html) explicitly warns that mathematically identical batched and sliced operations need not agree bitwise. This is the reason to retain scalar compiler default even with tested parity. A robust qualification would hash actual per-token row bytes for all 50,257 tokens, normal and high-dynamic projector sets, repeated seeds/state restores and all hardware/thread modes; a single equal norm does not establish exact address/feature identity. Do not silently substitute batched GEMM or sparse atomic scatter for original sum.
- [Taming Bitwise Behavior, 2026](https://arxiv.org/abs/2609.11356) investigates reduction order, partial-sum precision and FMA effects, with compiler enforcement and static verification. Its measured overhead/optimizations are on newer accelerators and cannot be claimed for T4; method suggests an explicit reduction-tree contract and test vectors that discriminate cancellation/order. This can guard future native exact projection kernels, not serve as hardware performance evidence.
- [Accelerating mitigation of GPU inference nondeterminism, 2026](https://arxiv.org/abs/2609.25624) proposes a fixed-shape-order fused-upcast kernel family. For Lane1, test FP32 feature order independently of token rank; a near tie may flip even when relative error is tiny. Such kernels change reduction order relative to historical projection unless explicitly matched, so first benchmark external frozen replay and exact receipts only. [Exact integer inference, 2026](https://arxiv.org/abs/2611.13730) illustrates cross-platform integer arithmetic, useful for already-integer hash/address computation. Quantizing the recurrent FP32 organism would be a different computation, not authorized by equality of the integer hash portion.
- [NVIDIA cuBLAS strided batched matrix multiply](https://developer.nvidia.com/blog/cublas-strided-batched-matrix-multiply/) and [kernel fusion 2026](https://developer.nvidia.com/blog/kernel-fusion-in-nvidia-cuda-optimizing-memory-traffic-and-launch-overhead/) show potential dispatch/intermediate traffic reduction for many small operations. Lane1 40 selected addresses per token, 64-D FP32 projection: one gather reads 10 KiB and returns 256 B; 64-row batch temp ~640 KiB. At 50k vocab, raw gathered payload ~512 MB before cache reuse, transpose/copy or BPE work. Chunk selection should fit actual L2/cache and avoid creating `[V,2048]` dense table (50,257×2048×4 ≈393 MiB). For T4, use profiler launch and memory traffic, exact integer addressing, no changed winner topk ties, no FP16 native substitution and no persistent mutable cache. Do not infer native state parity from external table compilation.
