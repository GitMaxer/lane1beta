# Y282 — exploratory basis geometry: clipping, not rank, dominates the failure

Same archived three Y279 seed cohorts, independent four-source basis and eight remaining fit sources per gain; rank8 fixed. Equal-rank residual/input/joint/random controls, anchor-validation ridge only. Basis selection explored before scoring this diagnostic; no fresh native ticks. Joint nonexpansive candidate fails every intermediate/held combined gate. However the observed source dynamics in this particular fixture are remarkably low-rank: joint basis retains >99.999998% of fit input energy and >99.999998% of residual energy across all seeds.

A clearly labeled **post-hoc factorization diagnostic** removes clipping for the *same* residual/joint rank8 bases; new ridge selection still only on anchor validation. This is not a new qualified gate. Joint-unclipped matches full 256D residual prediction to tiny MSE differences, whereas clipping substantially worsens conditional next-event prediction.

| Seed | Joint clipped intermediate / held MSE | Same rank joint unclipped intermediate / held MSE | Full 256D unclipped intermediate / held MSE |
|---|---:|---:|---:|
| 21701 | 2.923e−6 / 1.000e−5 | 2.660e−7 / 5.966e−7 | 2.660e−7 / 5.966e−7 |
| 21703 | 5.333e−6 / 4.070e−6 | 4.224e−7 / 2.938e−7 | 4.224e−7 / 2.938e−7 |
| 21707 | 3.555e−6 / 1.305e−6 | 2.598e−7 / 2.147e−7 | 2.598e−7 / 2.147e−7 |

This separates mathematical contraction from actual local dynamics: uniformly forcing nonexpansion can remove meaningful transient amplification. It does not show that unrestricted recursive rollout is stable. Y280 already preregisters clipped and unrestricted models with fresh independent rollout gates; keep that protocol unchanged. After fresh results, consider finite-horizon stability / input-conditioned amplitude envelopes rather than blanket norm≤1 if data justify it. Neither rank8 transfer nor unclipping is promoted from reused archival data. [Protocol](PROTOCOL.md), [results](results.json), [implementation](eval.py).
