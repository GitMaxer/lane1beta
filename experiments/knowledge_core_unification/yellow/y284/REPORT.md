# Y284 — finite-horizon gain envelope rather than blanket norm clipping

Motivation: [pseudospectra of linear operators](https://doi.org/10.1137/S0036144595295284) distinguishes eigenvalues from transient response; [Bernstein basis centennial review](https://doi.org/10.1016/j.cagd.2012.03.001) motivates convex-hull bounds and subdivision. Here we certify only the **fitted linear propagator** under specified gain assumptions, not the underlying native organism or model residuals.

For fixed gain t in one anchor bracket, A(t)^h is a matrix Bernstein polynomial even when endpoints do not commute. Recurrence for coefficient C[h,j] = (h−j)/h * C[h−1,j]A + j/h * C[h−1,j−1]B. Spectral norm is convex, hence bounded by maximum coefficient norm on bracket. De Casteljau subdivision tightens; endpoint evaluations provide lower samples. Independent gain per step over convex hull of anchor matrices yields a multiaffine product: maximum spectral norm exactly attained at a corner product in real arithmetic, enumerate only bounded short horizon. These are exact-real mathematical bounds with float64 implementation and numerical checks, **not directed-rounding interval arithmetic**. Affine offsets cancel for differences propagated by the same model and gains; prediction error of an unobserved physical system is not bounded unless independent residual bounds are established. Fixed subspace complement identity means full operator norm at least one.

Exploratory application to the **already fitted** unclipped rank8 Y282 diagnostic maps, three actual Y279 source cohorts. No fresh native ticks/no tuning/no model change. 15,390 direct dense-grid power comparisons inside bounds. All nine anchor spectral radii >1.46, so this is not merely stable nonnormal transient amplification: even spectral behavior of these fitted local maps is expansive. Finite-horizon bound modestly tighter than worst one-step product:

| Seed | Worst one-event norm | Fixed-gain h3 upper | h3 naive product | Fixed-gain h8 upper | h8 naive product |
|---|---:|---:|---:|---:|---:|
| 21701 | 1.593 | 4.016 | 4.042 | 38.296 | 41.460 |
| 21703 | 1.752 | 5.372 | 5.380 | 86.326 | 88.870 |
| 21707 | 1.589 | 4.013 | 4.014 | 40.551 | 40.694 |

For h1–4 varying-gain corner maxima were identical to the constant-gain upper bounds in this small fixture. These local fits may predict one step well without stable extrapolation; this is a reason to run Y280 predeclared recursive rollout and compare shared/clipped controls, not to change it. A later finite-horizon policy could explicitly budget amplification and refuse unsupported intervals, rather than automatically clipping or granting rollout. No native activation or source authority. Three tests cover noncommuting expansion, subdivision, varying convex combinations and a synthetic transient-stable example. [Actual map diagnostics](results.json), [implementation](envelope.py), [tests](test_envelope.py).
