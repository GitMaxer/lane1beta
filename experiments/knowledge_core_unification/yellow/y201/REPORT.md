# Y201 continuous source optimum: exact mathematical gain, no new decisions
Verified original 72 qualified actual source pairs, original grid alpha,
all full-vocabulary grid margins and represented delta bytes exactly
(up to recorded FP64 margin arithmetic tolerance). Concave 1D optimizer
and independent SciPy LP agree on every all-rival source optimum,
maximum objective discrepancy 1.12e-16 and interval gap <2.01e-12.
Three focused brute-breakpoint/tie/endpoint/invalid tests PASS.

| Seed | materially changed alpha (source improvement >.0001) | max represented margin gain | acquired source positive | recorded wrapper first winner matching source (detached) |
|---|---:|---:|---:|---:|
|3803|4/36|+.021406|24→24|24→24|
|3809|1/36|+.000989|13→13|13→13|

All72 actual previously observed wrapper bases scored with the new
source-only vector: **0 winner changes**. The four + one source margin
improvements are mathematically legitimate, but neither a new source
positive margin nor a new detached source-matching first decision.
Existing calibrated grid therefore remains the preferred simple
candidate; no actual alternate free generation or long-term proof.
Retain optimizer as detached numerical diagnostic only, not a new
runtime policy or package default. No main/shared.
