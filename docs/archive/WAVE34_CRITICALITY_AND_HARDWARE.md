# Wave34: bounded exact criticality acceleration and hardware research

Base `9ff448f`. CPU-only. No G3, Kaggle, CUDA, checkpoint, learned weights, or physical tick definition changed. No runtime cache added.

## Exact changes

- `CriticalityMonitor._mr_estimate`: when 16–128 positive lag correlations exist, compute the same Theil–Sen slope pairs with NumPy's row-major upper-triangle indices and separate float64 subtraction/division. Lags are strictly increasing by construction. Original multiplication and lag-mean reductions, positive-correlation selection, OLS fit, median, 65/35 blend, exp and clip are unchanged. Short / large custom windows retain scalar reference. No refactoring of the scientific estimator or criticality controller.
- `_validated_activity_total`: ordinary dense contiguous CPU FP32/64 uses a single `aminmax` (NaN-propagating) to check finite and nonnegative; same reference sum, finite-first exception order, empty behavior. Other dtype/layout/device and subclass paths retain reference.
- Existing opt-in `ordered_projection.qualify` now compares dtype/shape/device and raw contiguous bytes, not `torch.equal` on floating values. +0/-0 previously counted as equal despite different state hashes. The CUDA kernel and default execution policy are unchanged. CPU injected fake-device and CPU-reference routes exercise rejection, not real GPU qualification.

## Reproduction / limits

`tests/test_wave34_perf_criticality.py` carries independent historical scalar functions, 105 history cases covering different lag sizes and missing support, signed-zero/nonfinite/overflow/strided validation and dtype fallback, full serialized monitor state after 100 global + 16-zone ×1024 binary-spike observations and a window resize. Existing native criticality-control and multirate regression tests run alongside. CPU only (Torch 2.16.0+cpu, NumPy 2.3.5).

Alternating 10 repetitions (two Torch threads, one BLAS thread; process CPU and elapsed milliseconds independently reported; shared-host contention). All times are **operation/entry-point**, not full organism. Positive history is smooth with 512 samples; reset it per repetition in second entry-point benchmark. 16×1024 means synthetic activity count observations, not the G3 checkpoint.

| Entry | Wall old→new ms | Process CPU old→new ms | CPU ratio |
|---|---:|---:|---:|
| MR smooth history (100 calls/rep) | 3.96585→2.80741 | 3.24097→2.80730 | 1.15× |
| Validation 16×1024 (500/rep) | 0.97857→0.06504 | 0.77756→0.06502 | 11.96× |
| Validation scalar (500/rep) | 0.07813→0.03335 | 0.07813→0.03329 | 2.35× |
| Global push history not reset (30/rep) | 1.08474→1.10250 | 1.08495→1.10273 | 0.98× |
| Global push reset history (10/rep) | 1.59946→0.93842 | 1.59438→0.93872 | 1.70× |
| 16-zone push reset history (10/rep) | 110.47986→110.14403 | 80.63360→68.06523 | 1.18× |

The first global push run degenerates under repeated constant input, showing no measured speedup; the reset experiment keeps the intended positive-lag condition. Zonal wall speed is effectively unchanged in this contended run. No claim of whole-tick acceleration. No change to multirate tile metadata mutation count: bulk writes would alter observed version increments. No skipped physical ticks or hidden state.

## Hardware research: experiment candidates only

1. [NVIDIA cuSPARSE reproducibility and SpMV reference](https://docs.nvidia.com/cuda/cusparse/index.html): use preprocess only under unchanged index topology; sparse values may evolve. CSR/COO ALG2 non-transpose has repeatability guarantees on same environment. That does NOT guarantee matching dense BLAS arithmetic. Even memory alignment, algorithm, hardware or driver can break identical outputs. On current Lane1 plasticity/scaffold updates, a topology plan needs invalidation after mask/scaffold/restore changes; pin device/driver, indices, geometry and exact operand bytes, then compare actual ordered projection receipts across wake/sleep/repeated rollback. Keep default reference.
2. [NVIDIA Blocked-ELL SpMM](https://developer.nvidia.com/blog/accelerating-matrix-multiplication-with-block-sparse-format-and-nvidia-tensor-cores): available Volta onward, unlike Ampere 2:4 structured sparsity. For 32×32 connector blocks, a physical 1024×1024 matrix has 1024 possible tiles. At 10% tile occupancy, 103 tile payloads ×1024 FP32=421,888 bytes versus 4,194,304 bytes dense, plus metadata and row padding. But if busiest row has 12 blocks, Blocked-ELL allocates 32×12=384 tiles (1,572,864 bytes), increasing traffic 3.7× relative to occupied tiles. Histogram block row lengths first; use CSR vs ELL before promising acceleration. Batch independent external samples/timesteps only when recurrent dependencies permit. Nonfinite/signed-zero and duplicate tile summation order require strict parity. FP16 external surrogate only, native state FP32 preserved.
3. [Turing guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html) and [Ampere guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/): Turing's Tensor Cores support FP16 tile fragments including 16×16×16, 32×8×16 and 8×32×16; BF16 and structured sparse acceleration are later-architecture features. For external batch training, align inner width to 8/16 and use actual profiler counters before claims. Preserve FP32 accumulation, normalizer and membrane potential; verify overflow/GradScaler. Sparse FP16 cannot be claimed bitwise equivalent to native FP32. Keep cold-prefix and free-generation transfer gates.
4. [ADSEQ 2026 v2](https://arxiv.org/abs/2512.05906) studies autograd-capable delayed event queues across diverse accelerators; [EventProp delay learning](https://arxiv.org/abs/2501.07331) computes event-based gradients for weights and delays in recurrent SNNs. These are candidate external trainer algorithms, not evidence that live Lane1's discrete hybrid physics can skip ticks. For N=16×1024 and T=256, a dense FP32 trace alone stores 16 MiB per scalar field; 10% events represented as (int64 tick, int32 neuron, fp32 payload) occupy roughly 6.4 MiB plus offsets, ignoring allocator padding. At rate ≥25%, that representation loses its payload-only memory advantage. Compare actual queue bytes, active events, launch count, forward and gradient cost, endpoint resets and complete native receipts. Event ordering key must preserve original emission/delivery/zone precedence and within-tick duplicate behavior. Do not change actual learned delays, topology, subthreshold evolution, credit, or RNG until fixed-seed native tests support it.

No new runtime implementation of Blocked-ELL, delay gradients, skip scheduler, mixed precision, or GPU reduction activated here. These are focused hypotheses to benchmark after a separately authorized G3 preflight.
