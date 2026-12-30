# HDC92 — separate actual native physiological aggregates

962 recorded scored native observation rows, 14 existing arms, zero missing required hop fields. Not continuous ticks or energy. Nine actual channels (DA phasic per recorded tick, NMDA gain, temporal rate profile norm, feature norm, mesh winner count and four feature block norms). Fixed order8/16, window32, exact-recent hybrid retrospective ring oracle plus delayed reservoir. Lag beyond small ring, 1056 actual scored windows per nonconstant channel at order16. Median centered NRMSE:

| Channel | Ordered Legendre polynomial | Permuted control | Ordered exponential impulse | Ordered prefix mean |
|---|---:|---:|---:|---:|
| NMDA mean | .750 | .968 | 19.313 | 1.560 |
| DA per reported tick | .857 | .897 | .950 | 1.001 |
| Temporal rate norm | .669 | .858 | .841 | 1.028 |
| Mesh winners | .776 | .882 | .874 | .958 |
| Feature norm | 4.866 | 3.123 | 120.470 | 1.160 |

Near-constant four block norms show centered error >20,000 for naïve zero-state polynomial decoding; offset/transient dominates tiny signal variance. No hidden clipping, these negative outcomes are retained. Hybrid 8 recent rows exact mathematical oracle; beyond ring not better than pure Legendre on most channels (e.g. temporal rate .724 vs .669). Actual chronological dependence exists on several aggregate channels, but absolute offsets require explicit treatment. HDC94 tests fixed first-observed affine anchor or steady-state initialization and exact DC-constrained analytic impulse decoder at matched budgets, without a new learned feature. No reconstructing missing physical ticks or using as fact/answer authority, no native runtime.
