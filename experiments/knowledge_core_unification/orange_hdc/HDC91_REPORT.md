# HDC91 — Legendre memory, actual archived observation signal

New UCI LegHD preprint ([2026-11-30](https://arxiv.org/abs/2612.00269)) suggests window/order independent from HDC classifier width. Our implementation isolates ZOH reservoir, rather than reproducing the paper's classifier. 14 actual SHA-verified HDC06/HDC12 arm streams (66–71 score events each), 6 synthetic streams. Each archived scored observation is one ordinal sample; excluded unscored events, evaluation gaps and actual tick lengths are not silently zero-filled. Eight independent fixed signal projections, no target labels/fit. Two component tests, constant advance up to 1000 steps within FP arithmetic tolerance, explicit unknown gap refuses.

Median per-panel centered normalized RMSE, beyond exact small ring coverage (lag>=order):

| Signal | Order/window | Actual query windows | Legendre polynomial | Legendre impulse | Exponential impulse | Prefix mean |
|---|---:|---:|---:|---:|---:|---:|
| Actual recorded ordinal | 8/32 |1056|.893|.921|.925|.990|
| Actual recorded ordinal |16/32|528|.926|.922|.960|.988|
| Actual recorded ordinal |16/64|160|.995|.991|1.028|1.139|
| Synthetic smooth | 8/64 |11910|.008|.114|.180|.982|
| Synthetic step |16/64|7940|.281|.266|.413|.990|
| Synthetic white |16/64|7940|.909|.887|.948|.999|

The strong synthetic smooth-signal result is not generalizable to rapid actual feature changes. Near/within small ring, exact ring has zero error; full window is exact at higher state cost. At order8/window32, state512 versus full ring2048 bytes for 8 float64 channels, but A/B matrices576 bytes additional; at order16 matrix overhead is larger. This is a limited smooth-context compression candidate; **reject replacing exact factual/episodic address or native feature history**. HDC92 tests actual separate slow physiology aggregates and exact recent ring hybrid under fixed state budget. No model or source truth claim.
