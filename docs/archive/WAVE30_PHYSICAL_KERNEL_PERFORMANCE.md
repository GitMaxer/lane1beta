# Wave30 physical-kernel exact CPU optimization

Base `a9230fdec6ccd99fadb5b34cc41ac42e7b4eecf7`. No GPU run, no source organism checkpoint/weights changed.

## Recurrent 2-AG release

`column.py` formerly constructed a full recurrent resource update, clamped candidate, and scalar-conditional result even when release was zero. In the native `VolumeTransmission` producer the ejection threshold is over 200 ms of sustained activity. The inactive operation is therefore common, but actual G3 frequency has not been measured. The original selector leaves every raw resource bit unchanged when release maximum is nonpositive or NaN. A canonical contiguous CPU float32/64 non-autograd path reads the same predicate: inactive performs `resource.copy_(resource)` (keeps original owner and in-place version increment); active performs the same multiply/clamp directly, no redundant true-selector result. Other dtype/layout/shape/device or autograd inputs retain the original branch. No physical clock change or altered 2-AG gain.

At N=1024, each FP32 matrix is 4 MiB. Inactive eliminates three NxN transient tensors (12 MiB allocated by the original eager expression, not a measured peak); active replaces three matrices with one temporary, preserving the original in-place copy. Do not extrapolate this to end-to-end memory or GPU.

## Hierarchy legacy restoration

`MinicolumnStateHierarchy._ensure_restore_fields()` eagerly constructed nine default tensors on every tick even after initialized. Early return on valid initialized state; original missing-field/unusual scalar materialization branch unchanged. Existing owners are neither rebound nor written; no changes to tier decisions, exact lazy propagation, clocks, causal checks or statistics. A separate Wave30 physics patch may modify those other methods; this hunk is independent.

## Verification

47/47 actual PyTorch CPU tests (`test_wave30_physical_performance`, `test_volume_chemistry`, `test_wave13_core`, `test_v22_column_cost_conductances`). Ten tests use raw float32/64 bit comparisons of inactive/active release with signed zero, noncanonical NaN payload, infinite/out-of-range resources, nonpositive and NaN release. Pointer identity and tensor version increment exactly equal; malformed geometry and mixed dtype fallback preserve exceptions/bytes. 32-neuron actual cortical columns compare every output and whole portable runtime tree SHA each of eight ticks in four learning/telemetry configurations. Multirate 35/B1 and1024/B3, 64 mixed physical ticks per case, including NaNs, wakeups, missing/observed conductances; metrics and whole runtime tree SHA identical. Partial legacy restores preserve existing tensor object ownership; initialized path tested not to call `torch.full`/`torch.zeros` at all.

## CPU timing (not G3 or T4 performance)

PyTorch 2.16.0+cpu, 2 intra-op threads. Shared cloud CPU is contended, especially in large-matrix arm; these medians are isolated, hardware-local observations, not guaranteed speed estimates. Twelve alternating repetitions of 30 calls per ejection variant, 12×1000 calls for restore guard, eight alternating 64-tick hierarchy trials, six alternating 12-tick ordinary column trials. Times in ms/call or tick:

| Arm | Reference | Fast | Ratio |
|---|---:|---:|---:|
| Recurrent resource N128 inactive | 0.1152 | 0.01029 | 11.20x |
| Recurrent resource N128 active | 0.1124 | 0.06445 | 1.74x |
| Recurrent resource N1024 inactive | 12.1016 | 0.01953 | 619.63x |
| Recurrent resource N1024 active | 8.8056 | 0.83274 | 10.57x |
| Initialized hierarchy restore guard | 0.01622 | 0.001502 | 10.80x |
| Full hierarchy update N1024 | 0.70110 | 0.57263 | 1.22x |
| Actual column N128 (learn OFF, telemetry OFF, 2/12 active eject ticks) | 5.20667 | 5.37664 | 0.968x |

**Negative result:** no whole-column speedup demonstrated at N128 in this benchmark; the small regression may be noise or overhead, not a net win. All comparative column and multirate endpoints had exact runtime SHA. Large isolated ratios are mainly avoided full-matrix allocation/work and should not be multiplied into a speedup figure for the entire organism. The CPU ejection branch is independent of T4; CUDA remains the reference path. Strict G3 source/state preflight, actual profiling and warmup/retention gates remain required for any claims about the target organism.
