# Wave33 exact CPU synapse kernels and numerical contracts

Base `2f5e76a25d0b5820d60088ec9c6dff0ae8742549`. No production G3, GPU, Kaggle or checkpoint/weight update. No cache or change to clock ownership/chemistry/training rules. No batched tile writes; preserve the former per-tile version and mutation events.

## Retained optimizations

1. `core/synapse.py`, `_bounded_masked_sample`: if the active masked count already fits the declared sample budget, same-shape canonical CPU strided/numeric masks can use lexicographic `nonzero` coordinates directly to gather exactly the selected logical entries. Previously the slow path generated coordinate tensors for every logical cell in chunks, then discarded inactive entries. The old contiguous boolean fast path, dense stride sampling policy, empty-sample fallback, different logical shapes, unusual types/layouts, and accelerator path are unchanged. Output sample values, order and raw bits tested against literal base-commit oracle. Index storage scales with the bounded selected count for this branch; no persistent cache.
2. `GenesisSynapse.advance_time`: clamp the newly allocated mask × pre-activity matrix in-place instead of allocating another full temporary. The existing resource spend and min-clamp remain in the same order, with exactly the same owner/version events. At N1024 FP32 this eliminates one 4 MiB temporary allocation per spend; not a measured peak memory figure. Legacy active learning already used the in-place temporary clamp.

## Reproduced numerical correctness defects

- True singleton batch mean is not bit-equivalent to a row clone/view. On PyTorch 2.16 CPU, float32/64/16/bfloat16 mean of one `-0` returns `+0`; old shortcut leaves `-0`. Actual `GenesisSynapse.advance_time` with -0 pre/post traces and singleton -0 activity produced stored int32 bits -2147483648 instead of 0. Restore `_batch_mean` for physical traces, preserving independence when the caller uses a 2-D alias. Similarly, `MinicolumnStateHierarchy.update_tiers` actually stored -0 in `v_sleep`, `adapt_sleep` and conductance snapshots on COLD transition; restore true mean for persisted physiology. Absolute afferent/spike views feed comparisons only (no stored sign), so their safe existing decision shortcut stays. Tests validate actual COLD and wake trajectories for all four dtypes.
- Mixed scalar gate batching: `torch.stack([float16(0), int64(10_000_000)])` promotes the finite int to float16 infinity. Actual `GenesisSynapse.learn` falsely rejected the finite tensor `ca_plateau_fraction`, contrary to its documented clamp rule. Explicit float64 conversion only for mixed-dtype scalar groups before the existing one-read/device host check matches independent Python float conversion. Homogeneous groups and real nonfinite rejection are unchanged. Actual finite-clamp vs already clamped learning output and complete state SHA are identical.

## Rejected performance arms and measured limits

- Protected all-eligible CPU reservoir scalar multiplication was byte- and version-exact, but initial isolated test at N1024 was slower (12.22→23.68 ms, ratio 0.52x). **Discarded; `_decay_weight_reservoirs` restored byte-for-byte to base.** No new protected or scaffold semantics.
- Entire frozen `advance_time` initial contended benchmark N1024 14.51→18.23 ms (0.80x), including necessary true-mean correctness restoration; no whole-clock throughput acceleration claim.
- GPU sparse quantile path retains old implementation. The in-place fresh resource product clamp is an identical pointwise operation, but GPU speed and exact G3 behavior have not been tested.

## Final isolated CPU measurements

Torch 2.16.0+cpu, 2 intra-op threads, alternate arms. 8 repetitions × 3 calls for actual full masked quantile (sample + sorting), 10×10 for actual spend matrix product/clamp/subtraction/clamp. Measured wall and process CPU time per call; shared cloud CPU contention can change absolute times. Every timed comparison checks exact corresponding sample/quantile/resource contents. Dense quantile is deliberately unchanged, included as noise control.

| N1024 strided masked quantile | Selected active | Wall reference→new ms | Wall ratio | Process CPU reference→new ms | CPU ratio |
|---|---:|---:|---:|---:|---:|
| 1% mask | 10,399 | 73.24→11.54 | 6.35x | 146.53→23.04 | 6.36x |
| 10% mask | 105,180 | 54.35→16.07 | 3.38x | 108.33→31.87 | 3.40x |
| 50%, original dense stride fallback | 523,832 | 25.78→27.75 | 0.93x | 51.25→55.71 | 0.92x |

| Isolated resource spend | Wall reference→new ms | Wall ratio | Process CPU reference→new ms | CPU ratio |
|---|---:|---:|---:|---:|
| N128 | 0.0296→0.0301 | 0.98x | 0.02945→0.02994 | 0.98x |
| N1024 | 3.648→3.081 | 1.18x | 7.290→6.087 | 1.20x |

These demonstrate local operation gains at large shape, not faster end-to-end organisms or native training. Exact target G3 validation and wall-time profiling remain outstanding.

## Final regression verification

146/146 CPU tests passed (`test_wave33_perf_synapse.py`, existing bounded quantile/strided, Wave32 engineering integration, Wave13 core, v22 multirate criticality). Directed tests include literal base sample oracle for transpose/stride/expanded layouts and nonbool/NaN masks, signed zero/NaN payload sample bytes and different-shape fallback; full frozen resource clocks, raw nonfinite forced-gate parity and resource version deltas against base; true singleton mean alias and signed-zero state; mixed dtype clamp and NaN fail-closed; actual 64-neuron externally clocked column learn ON/OFF eight ticks each exact full runtime tree SHA and outputs on ordinary inputs; actual COLD/wake signed-byte state parity against independent mean reference at fp16/bf16/fp32/fp64. The signed-zero and mixed finite clamping defects are intentional corrections, not preservation of the former erroneous outcome. No GPU or checkpoint substitution.
