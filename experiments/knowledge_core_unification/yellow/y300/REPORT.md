# Y300 — continuous gain-conditioned Grassmann chart interpolation fails to solve novelty

Motivated by [Grassmann manifold interpolation](https://arxiv.org/abs/1902.06502) and [geodesic interpolation for reduced models](https://epubs.siam.org/doi/10.1137/24M1628591). Keep Y297 primitive physical coordinate system and independently witnessed 2D early base. For each of three gains .35/.55/.75 learn an orthogonal rank2 new-phase residual chart from the same eight fit sources' actual fourth event. Use principal-angle Grassmann geodesic between adjacent gains (no extrapolation), with explicit refusal for ambiguous alignment. Equal-rank controls: chordal projector mean, nearest anchor, globally pooled rank2, naive linear interpolation of basis vectors. Strong larger-budget pooled rank4 and adjacent union rank4 also reported. Orthogonal complement to old base audited; basis-gauge invariance and endpoint tests passed.

| Seed | Geodesic intermediate / held remainder | Pooled rank2 | Pooled rank4 |
|---|---:|---:|---:|
| 21911 | .248% / .203% | .261% / .185% | .155% / .150% |
| 21913 | 37.787% / .689% | 37.466% / .633% | 32.407% / .015% |

0/2 equal-rank gates. The learned adjacent gain charts are already very similar: maximum principal angles .0883 rad (5.06°) in seed21911, .0359 rad (2.06°) in seed21913. This is inconsistent with attributing the large observed out-of-span intermediate error to a simple smooth rotation between gain anchors alone. Source/phrase or phase-regime distribution may matter far more. No extrapolation, no dynamic trajectory prediction or inference from absent states, no new physical ticks. Keep old source-oriented chart acquisition evidence, do not install gain rotation as automatic policy. Preregister identical side diagnostic before last Y280 seed21917, no parameter selection after the fresh receipt. [Measured archive comparisons](exploratory.json).
