# GOA-Orange · Cross-space Atlas, stage CSA-01

**Status:** detached, candidate-only research component; no native learning,
decoder, ZAP, ASAP, graph search, or HKB write. The geometric model cannot
grant execution authority. No claim of natural-language or biological transfer.

## Contract

- Existing `hkb.body.KnowledgeBody.read` is the sole factual reader.
  A bounded region request has explicit scope, context, time, ordered
  microfacet labels, and one-orientation HKB query packets supplied upstream.
  This module performs no graph expansion; Yellow supplies candidate queries.
- Only a uniquely observed target identity with complete observed requested
  facets becomes a point. Preserve the exact canonical query, complete HKB
  `Frame`, entity opaque ID and anchor digest, polarity/status, direction
  (predicate/from role/from identity/to role), context/time, and source,
  revision, independent-group, raw and claim SHA receipts. Missing or
  contradictory facets are not zero-filled or averaged. Incompatible
  observed local duplicates are withheld. HKB's declared independence is
  respected, not claimed externally authenticated.
- Every requested triad `p=(p0,p1,p2)` is projected to the orthonormal
  simplex tangent coordinates
  `T(p)=((p0-p1)/sqrt(2),(p0+p1-2*p2)/sqrt(6))`. Since the simplex sum is 1,
  this is invertible on the affine plane and preserves Euclidean chord
  distances exactly (modulo floating arithmetic). The original HKB value
  remains unchanged; the 64D cue is parsed and preserved in the query, not
  silently reinterpreted as knowledge.
- Overlapping regions share identical canonical query reads. Nested facet
  subregions can be derived with zero additional reads, preserving the
  original charts. Different widths may interact through an explicitly
  declared equal-width overlap; all other dimensions remain outside the
  output. No automatic discovery of an unidentified subspace is claimed.
- Contextual alignment uses the **same authenticated HKB anchor digest**,
  never nearest-geometry identity inference. For explicitly reserved fit
  anchors, center each chart, compute `Xc.T @ Yc = U S Vᵀ`, and set the
  orthogonal row map `R = U Vᵀ`, `t = mean(Y) - mean(X) @ R`.
  Require full rank and at least d+1 fit anchors; refuse if validation
  anchors are not distinct and witness-group-disjoint from fit, or if either
  fit/validation max residual exceeds the caller-declared tolerance. The map
  is O(d) including reflections; no scaling/nonlinear structure is assumed.
  This is classical orthogonal Procrustes, not a novel mathematical claim.
  The engineering contribution is a bounded, contextual, receipt-qualified,
  readout-neutral atlas and its exact amortized reader.
- Requalification rebuilds the exact original observed *and refused* frames
  and derived geometry for the involved areas. Changed source, relevant
  contradictory/new observations, forged coordinates or transform fail closed.
  Unrelated areas may change; a relevant region change invalidates its map.
  Projected points contain the map's fit/validation receipts and the source
  point's receipts, not an asserted target observation. All candidates have
  `execution_permitted=False`.

## Controlled A/B

Run `OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_cross_space`.
The actual HKB code admits synthetic declared external observations (two
groups per relation). No independent external experiment or organism is
claimed. Across 6 independent seeds, widths 2/4/8, and clean/noisy
(`sigma=0.012`) local coordinate charts, there are 36 panels and 864 held
target points. Only fit and validation target queries enter the map; held
targets are read afterwards solely for scoring. Fit groups, validation
groups, and held groups are disjoint by construction. Validation max
distance threshold 0.08 is fixed before scoring; all competitors share
exact HKB queries and fitted samples. Controls: identity, translation,
unrestricted affine least squares, and ridge affine with lambda selected
using leave-one-fit-anchor-out only. The two affine controls consume the
same fitted map bytes as the rigid map (d*d+d FP64 parameters).

| Width | Noise | Qualified maps rigid/OLS/ridge | Correct nearest on all 144 held targets, rigid/OLS/ridge (refused panels count as no result) | Median RMS on rigid-admitted panels, rigid/OLS/ridge (diagnostic incl. comparator refusals) |
|---:|---:|---:|---:|---:|
| 2 | 0 | 6/6/6 | 144/144/144 | 7.55e-17 / 1.57e-16 / 8.02e-17 |
| 2 | .012 | 6/6/6 | 96/83/82 | .02047 / .02527 / .02603 |
| 4 | 0 | 6/6/6 | 144/144/144 | 1.17e-16 / 2.15e-16 / 1.69e-16 |
| 4 | .012 | 6/4/4 | 141/90/85 | .02853 / .04260 / .04335 |
| 8 | 0 | 6/6/6 | 144/144/144 | 2.52e-16 / 1.19e-15 / 2.88e-16 |
| 8 | .012 | 5/2/2 | 120/48/48 | .04519 / .05835 / .05915 |

Clean affine controls match the geometry, so there is no clean-task accuracy
advantage. Noise results show a useful rigid inductive bias when the data
generator truly is rigid: 35/36 vs 30/36 qualified maps, 789/864 vs 653/864
OLS and 647/864 ridge on all held points. On noisy panels, the rigid
diagnostic RMS decreases vs ridge by 21.3%, 34.2%, and 23.6% at 2D/4D/8D.
One noisy 8D panel abstains; geometry is not universal.

### Identical-batch optimization

After the same exact requalification and transform reconstruction, 24
projected entities can share one source-current region read. Every projected
point preserves its own source path plus common map evidence; batch outputs
match scalar coordinates, roles and receipts exactly. Across 35 admitted
panels, 840/840 projections match; scalar requalification uses 41,280 HKB
calls versus 1,720 in batches (24× fewer). Initial extraction uses 1,776
calls and evaluation adds 864 separate calls. The per-panel timing
comparisons in the JSON are local CPU wall-clock only, not whole organism or
energy measurements.

Memory is reported as real compact-array logical bytes rather than Python
RSS: 48/160/576 bytes for either rigid or equal-width affine map at 2/4/8D,
704–3,584 bytes for materialized geometry across two regions. The unique
canonical HKB source-query and frame receipts occupy 56,787–90,299 logical
bytes in these panels; source qualification dominates geometry memory.
Receipt storage compression and owner-pinned cache optimizations remain
future work, not claimed by this stage.

## Regression tests

`OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_cross_space -v`

Tests cover exact cross-context reconstruction, held-out target not read by
fit/calibration, batch parity, nested explicit shared subspace, overlap read
deduplication and budget, relevant revocation and unrelated preservation,
formerly unknown query becoming observed, duplicate/facet conflict refusal,
rank-deficient or forged overlap, witness group leakage, inconsistent
validation, forged local geometry/map, unknown target and rank-guard
weakening. The HKB canonical journal is byte-identical before/after all
benchmark projections.

## Limits and next research

The fit and validation anchors currently require a shared explicit HKB
identity, a full-rank rigid overlap, and a declared tolerance. Real semantic
cross-device or cross-actor transfer has not been measured. A sensor view of
one trial must not be duplicated as two independent HKB truth groups.
Potential next steps: learn partial isometric overlap (and preserve its
unsupported dimensions explicitly), robustly isolate true contextual
exceptions without absorbing them into the orientation, check independent
calibration, and test genuine held physical effects with source-current
leases. The native interface should consume verified role/source paths and
the atlas/map digest through existing admission; never infer native role
addresses from raw geometry.
