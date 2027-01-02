# CSA16 — maximal certified stable arbitrary local subspace

## Geometry

Base orthonormal target rowspace Q and whole-FIT-group perturbed
rowspaces Q_j define \(A_j=Q Q_j^TQ_j Q^T\). For coefficient
subspace V (orthonormal columns), require
\(\min_j\lambda_{\min}(V^TA_jV)\ge\tau\), with explicit conservative
floating margin. These eigenvalues are squared principal-angle cosines
(see Björck & Golub, 1973, [DOI 10.1090/S0025-5718-1973-0348991-3](https://doi.org/10.1090/S0025-5718-1973-0348991-3)).
Axis diagonals alone cannot certify arbitrary linear combinations.

Rank upper bound is the minimum over folds of eigenvalue counts above
the threshold (Courant-Fischer). Search from that bound down. For
2D/rank1, each support is c+a cos(2θ)+b sin(2θ); evaluate all stationary
points and pairwise crossings of the lower envelope, not a stepped
angle grid. With strict floating margin, the method certifies global
maximum feasible rank when the upper bound is reached (or negative
2D envelope tightens it). For higher rank, deterministic bounded
candidate families: fixed prefix, bounded axis subset search, mean
projector, worst-fold blends and iterated worst-fold aggregate.
**This is maximal rank among tested certified candidates**, not
claimed global nonconvex optimum where the upper bound is not reached.
Canonical ambient projector-axis orthonormal basis removes eigenvector
sign/order ambiguity; physical unique 2D maximin direction invariant
under base reparameterization. Exact same-input digest deterministic.
Discarded combinations plus original orthogonal complement remain
unknown, never mean-filled as facts.

## Actual participant-held geometry

3,522 arm/context records, 300 unique FIT-family records. HAPT 144
rank2: 83 retain2,60 exact angular salvage1,one proven no feasible
stable subspace; all144 maximal rank certified. On reduced60,
prefix/axis58 stable, mean projector60 (arbitrary median worst support
+0.0014 vs mean, +.0057 vs prefix), refit53. Median selection
1.87ms, reduced2.37ms.

WISDM 156 rank4 FIT families:20 retain4,90 retain3,46 retain2.
Rank upper bound reached110/156; one-rank unresolved gap46.
On136 reduced cases, equal rank stability:
- arbitrary 136/136,
- fixed prefix78/136, best fixed axis subset91/136,
- simple mean-projector eigenspace111/136,
- independently lower-rank refit30/136.
Median worst principal support gain .0596 vs prefix, .0513 vs best
axis, .0188 vs mean projector. Median selection17.23ms (reduced17.98ms)
on existing fold maps. Geometric support gain under perturbation is real;
it does **not** make a true source claim or improve prediction by itself.

### Independent projected CAL, equal-rank controls

Same participant separation as CSA15, no held tuning. Stable geometry
threshold.8, measured target residual coverage≥.20, projected CAL max
RMS≤.25 HAPT/1.5 WISDM and ≥.05 gain over FIT mean. Mean baseline
exempt from gain-over-self (strong control). Equal represented rank for
prefix, axis, mean projector, refit, projected direct-full ridge, and
projected mean. Direct full projection inherits chosen output subspace
as numeric control, not an independently certified full rowspace.
Serving projection can precompose to same source×rank factor bytes.
No claim of reduced total persistent memory (base map/source receipts
still required).

|scope|arbitrary correct/served|fixed prefix|mean-projector|projected full|projected mean|
|---|---:|---:|---:|---:|---:|
|HAPT known|170/180|142/150|160/170|170/180|215/240|
|HAPT held endpoint|115/120|106/110|116/120|115/120|172/190|
|WISDM global known phone→watch|158/172|158/172|158/172|159/172|68/76|
|WISDM global known watch→phone|270/283|256/268|256/268|270/283|81/95|
|WISDM held activities phone→watch|28/31|28/31|28/31|28/31|30/31|
|WISDM held activities watch→phone|107/110|107/110|107/110|107/110|43/47|
|WISDM local phone→watch|145/156|56/61|117/124|132/142|319/339|
|WISDM local watch→phone|83/95|24/31|83/95|83/95|186/192|

Predictive benefit over fixed subspaces is conditional; projected
mean and projected dense are strong controls. Local phone mean
unqualified diagnostic projected RMS .820 vs arbitrary .859, watch
.962 vs .976. Therefore no universal default, especially no
replacement of a simple sufficient mean. Geometric salvage can
retain independently verified useful span, not make all discarded
directions meaningful.

## Actual HKB source-current candidate

48 controlled actual HKB chart fixtures, rank2/3 requested, 41 base
qualified (6 insufficient coverage,1 inconsistent validation).
21 rank2→2,17 rank3→2,3 rank3→3; all41 maximal rank verified. Separate
independent CAL qualifies40/41 (one insufficient stable coverage).
All17 reduced chart cases qualify, but all equal-rank fixed prefix,
axis and mean-projector controls also qualify. Mean held actual
projected error .00498 arbitrary vs .00472 prefix/axis, .00474 simple
mean projector, .00707 full-ridge projection, .17484 projected mean.
The elaborate selection is **not** better than fixed prefix here.

40 certificates,200/200 source-only mutation and source-current
checks: unrelated source revision and protected neighbor exact,
requested stale receipt and current refresh, forged CAL metric
refused, independent extra CAL source revision stales only stable
certificate, map source support revocation blocks it. Stable output
only coordinates in canonical known target basis, target origin,
explicit unknown rank, exact source/current/CAL pins and typed roles,
no full target field. Original strict ranked projection remains
unchanged; no facts modified by operator, no native permission.
Median stable current72 HKB reads vs base62, 137 vs91ms for same
two queries; no efficiency or power claim.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_stable_subspace  --hapt /path/hapt.zip --descriptors /path/atlas-descriptors.json
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_cross_space_stable_subspace
```

All numeric and HKB panel rows in accompanying artifacts. Six tests:
exact angular criterion and impossible case, general certified maximal
rank, canonical projector basis, explicit unknown complement, actual
HKB exact projection, forged certificate and source-only locality.
Combined CSA01–16 suite verified. This is read-neutral geometric
research, not native cognitive execution.
