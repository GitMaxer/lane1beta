# RFC-03 — Dynamic Contextual Manifolds

Research-only extension of RFC-01 and RFC-02. Anchor coordinates and discrete
role identities stay unchanged; the geometry used to rank candidate routes
can change with the observed context. No native mesh, Genesis truth engine,
trainer, decoder, chemistry or checkpoints have been modified.

## Metric field

For fixed context cue c and externally supplied access/budget gain g ∈ [0,1]:

    G(c,g) = I + g sum_j w_j(c) U_j diag(delta_j) U_j^T

The columns of each U are orthonormal, its rank is bounded, and every delta
is in [-0.8, 8]. Weights are a convex combination (nonnegative, sum 1), hence
the metric is positive definite with eigenvalues in [0.2, 9] for every
accepted view. That implies symmetry and the triangle inequality for the
square-root distance in a *fixed* view. This is a contextual field of local
Mahalanobis charts, not a general Riemannian geodesic solver or proof of
nonzero intrinsic curvature.

A reference, observed preferred route and alternative route form a preference
receipt. The alternative is a competitor, not a negated assertion. One
independent event ID per row is required; external provenance/dedup must
attest actual independence. Fit evidence is explicitly supervised by observed
preferences, not by hidden context labels or hidden metric axes.

- Cue prototypes are formed by bounded local grouping without a supplied
  chart count. Require training and independent calibration event support.
  The cue itself is supplied, not yet discovered from native activity.
- Contrastive covariance of preferred vs alternative displacements yields
  candidate eigen-directions. Fit bounded eigenvalue changes using regularized
  logistic preference loss. Calibration selects rank under a budget (4 in
  the synthetic audit). Gate gain versus Euclidean, versus a null predictor,
  and a Wilson lower accuracy bound greater than chance. This is an empirical
  promotion gate after rank search, not a formal statistical guarantee.
- Use the nearest <=4 chart centers for tiny convex-hull projection, reject
  extrapolation with excessive residual or span. Barycentric weights
  interpolate on a nondegenerate local simplex. This assumes compatible
  intermediate contexts; across changing neighborhoods no general smoothness
  or accuracy guarantee is claimed.
- Reserve a separate half of the calibration events for an empirical
  preference-margin threshold (target 8% calibration error on selected rows).
  `require_margin` ranks no candidate if the leading gap is unsupported.
  Thresholds are at full modulation gain only; blended context thresholds
  are conservative heuristics, not calibrated posterior probabilities.
- External normalized accessibility and energy multiply to the bounded gain.
  Zero restores Euclidean geometry and skips low-rank corrections. No actual
  ZIWAGO neurotransmitter or energy model is changed.
- Rank search over a supplied candidate set uses only vector projections;
  it does not materialize a dense metric on inference. A candidate receipt
  records snapshot hash, queried identity, cue, weighted chart revisions,
  modulation and residual. It is always geometric_candidate and cannot
  assert relations or mutate synapses.

## Plasticity and new virtual axes

`extend` admits out-of-hull cue patterns only with distinct fit/calibration
events and validated preference advantage. Used event IDs are tracked to
prevent replay-based growth. Existing Chart objects, IDs and matrices remain
unchanged. An appended chart may introduce directions outside the span of
old metric factors, using the existing immutable anchor coordinates. It does
not increase raw anchor dimension; virtual geometry gains independent axes.

`refine` fits an alternative local metric from fresh evidence, combines it with
the old metric at a bounded rate, compresses to the rank budget, checks spectral
trust radius, independent preference gain, and protected replay accuracy and
loss. Replay is not used to fit candidate axes. Rejecting returns the same
snapshot. Accepting returns a new version, with only the target chart revision
changed. The old snapshot remains valid, other charts remain exact; dynamic
routing can still change after chart addition and is explicitly audited. Reuse
of protected replay across repeated successful experiments can itself cause
selection overfitting. Production needs source-attested replay, fresh evidence,
bounds and native arbitration before actual adoption.

RFC-02 interoperability is supported by a factorized metric cosine:

    K_c((i,r),(j,s)) = cosine_Ganchor(z_i,z_j) * cosine_Grole(u_r,u_s)

A role chart is optional; the ordinary role cosine is retained if absent.
The unit test checks against an explicit Kronecker-product metric using a
trained RFC-02 bank, but production never materializes this product.
RFC-01 exact role ID and event truth paths are separate.

## Protocol and results

Run with NumPy 2.3.5:

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    OPENBLAS_NUM_THREADS=1 python experiments/relational_fiber/audit.py --out rfc01.json
    OPENBLAS_NUM_THREADS=1 python experiments/relational_fiber/role_audit.py --out rfc02.json
    OPENBLAS_NUM_THREADS=1 python experiments/relational_fiber/manifold_audit.py --out rfc03.json

5 trials, 24D unit anchors, disjoint IDs across fit/cal/test. Two hidden
rotated metrics (two perturbed directions each), 1,400 train, 500 calibration,
650 held-out preference events per chart per seed. Cues are supplied 2D
coordinates with small independent noise, not hidden chart labels.
1,500 unseen interior cue preferences per seed use a convex mix of hidden
metrics. Third metric/novel cue: 1,400 fit, 500 calibration, 650 held-out
events per seed. Additional independent refresh/confirmation and protected
replay batches (2,400/800/1,000 per seed) test local revision and conflict.
Comparisons include global learned rank-four, matched low-rank diagonal and
full spectral rank budget (rank selected with the full calibration partition).
None sees held-out preferences or hidden axes. Five-seed synthetic results:

| Known contexts, preference ranking | Correct / 6,500 |
|---|---:|
| Fixed Euclidean | 4,834 |
| Single learned global metric | 5,009 |
| Per-context diagonal rank budget | 4,833 |
| Per-context full spectral rank budget | 5,625 |
| RFC-03 rank budget 4 | 5,630 |

Held-out interior cues: interpolation 6,527 / 7,500, nearest single chart
6,279, global 6,088, identity 5,765. Chart rank automatically selected 2–3.
For identical triples with opposing true preferences across two contexts:
1,016 / 1,777 correct in **both** contexts (a fixed deterministic ordering
cannot satisfy both by construction). Incorrect cues yield 4,306 / 6,500.
Selective margin gate: 4,910 correct and 427 wrong of 5,337 accepted
(92.0% conditional correct, 82.1% coverage; 1,163 abstentions). Not a
guaranteed risk bound. Random target preference controls rejected 5/5.

Novel context: 3,250/3,250 abstentions before birth; 2,805/3,250 correct
after independently supported birth. Exactly one new chart per seed.
Old pinned metrics and anchors bitwise unchanged; 13/6,500 dynamic binary
decisions changed after expansion. Replayed/insufficient evidence: no births.
Mean 91.8% of new axis squared mass outside span of initially learned axes
(synthetic orthogonal hidden directions; no raw dimension growth).
5/5 valid same-context refreshes passed, protected replay accuracy 85.28% →
88.66%; conflict rejected in 5/5 by trust, and also 5/5 by protected replay
under a relaxed trust threshold. Old snapshot hashes unchanged.

For 10 learned charts across five trials, stored numeric factor payload
4,400 bytes vs 46,080 bytes for dense float64 matrices (10.47× reduction).
Excludes chart metadata, cue centers, provenance sets, fit workspace, and
any Python/index/GPU overhead. This is not a measured runtime speedup.

## Limitations and next gates

- Synthetic comparison labels are generated from deliberately compatible
  low-rank metric families and provided context descriptors. This is not a
  natural sentence/causal graph experiment. Similar performance to full
  spectral rank is expected on this family; no universal gain is claimed.
- A fixed symmetric context metric cannot represent direction or establish
  relations/causal truth. Native Genesis eligibility/conflict and neural
  credit/energy gates stay authoritative.
- No out-of-hull extrapolation; some novelty within the hull is not detected.
  The greedy cue budget can miss rare clusters; confidence under cue shift or
  multi-context mixture is not guaranteed. True local geodesic curvature and
  noncommutative operators are not implemented.
- Candidate ranking scans supplied IDs; no ANN, native spike integration,
  neural chemistry, learned causal context encoder, or GPU timing. Need
  native source-attested traces, learned context gating, evidence-preserving
  persistence, continuous retention, and paired replay before production.
