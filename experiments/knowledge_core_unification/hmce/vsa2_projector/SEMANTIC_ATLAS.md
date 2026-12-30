# VSA 2.0 Stage 2 — Versioned Adaptive Semantic Atlas (VASA)

**Status: detached experimental Stream A mechanism, not native activation or a factual memory.**
Architecture basis: [SYNARCH #114](https://github.com/GitMaxer/lane1beta/issues/114#issuecomment-8235374115).
User direction: fixed-width computational unit, evolving space inventory; old
knowledge must not be reinterpreted when charts grow or split.

Complement to HMCE's `Dictionary` / `SpaceGraph` learned neighborhoods and
operators, and HKB's separate fact authority. No HMCE/HMCE2/HKB/Flat runtime
or checkpoint change. Stage 1's canonical 64-axis microzone classifier is preserved.
The new catalog is not an alternate HKB, and does not claim that a discovered
numerical neighborhood is a naturally understood concept.

## Contract and math

A 64D observed vector x belongs to a frozen input coordinate chart (not a
typed category index). Each catalog has a caller-supplied namespace, a monotonic
numeric space ID, revision, context, optional canonical anchor indices with
schema SHA, and independently reviewed geometry/evidence. IDs are local to
the namespace; they do not encode labels. Chart state records center mu,
orthonormal basis Q from fit-only covariance eigendecomposition, positive
per-direction scales s with covariance shrinkage, and radius r calibrated
using a predefined grid on separate positive/negative groups.

    encode: z = ((x - mu) @ Q) / s
    decode: x = (z * s) @ Q.T + mu
    support: ||z|| / sqrt(64) <= r

The full orthonormal chart preserves coordinates invertibly up to floating
point error. Local metric may change with experience; old metric and old
coordinates remain immutable and addressable. This is a true change of
coordinate basis/scale, not expansion by appending fabricated features.
An old memory address is (namespace, space ID, revision, coordinates, source
receipt/group). It does not get rewritten following a revision or split.
`transport` returns **candidate** coordinates in an explicitly selected
descendant that admits the point, preserving the original address; otherwise
it refuses. Historical `infer_pinned` retains the exact originating link.
A split allocates two *new* IDs and retires the original routing head, not
its archived geometry or relations. A revision changes version, not ID.

### Lifecycle and evidence gates

- `birth`: calibrated positive support vs explicitly reviewed negative groups;
  if existing charts share scope, at least 90% held positives must be novel.
- `refine`: requires new fit groups, fresh lineage calibration, at least 80%
  overlap with old support on held positives, plus optional protected observed
  points that retain active support. Out-of-lineage semantic jumps are refused.
- `split`: learned deterministic two-means on observations, no child labels.
  Held within-cluster distortion gain >= .55, fit separation >= 2 pooled RMS,
  parent coverage >= .90, and independent positive/other-child-negative
  calibration per child. A unimodal split is refused. No automatic child
  relation inheritance or old address reassignment.
- `learn_link`: fitted affine isometry from independent ordered paired
  observations (full-rank fit; orthogonal Procrustes), calibrated on held
  pair residual relative to centered target spread. The link stores immutable
  numeric ID and exact source revision. Its output is inferred, never a fact.
  `carry_link` requalifies an unchanged link on a descendant using fresh pairs.
  The source chart for each step of a composition is selected from the actual
  previous output vector; no endpoint ID or target answer appears in the query.
- `fork` / `publish`: single-writer off-line staging and compare-and-swap
  digest check preserve all prior chart/link records. Stale forks fail.
  Optional fresh protected observed cue/role paths must retain active
  inferred content and coverage within a fixed tolerance; refusal is atomic.
  Historical retention is mandatory. Active retention is only qualified for
  the protected cohort. This is not a concurrent lock or signed witness service.

One observation per declared independent group; group/receipt overlap and exact
feature overlap across fitting/calibration partitions are rejected. The caller
must verify real source independence and factual authority; strings and
fingerprints cannot prove it. Inferred inputs never satisfy acquisition gates.
Calibration risk is empirical, not a probability of truth or a statistical
coverage guarantee. Context is exact and explicit. Ambiguous/out-of-support
inputs refuse, not default to a category.

### Sparse output and computational bounds

An active chart candidate carries numeric chart/version, 64 coordinates,
anchor schema SHA, relative support radius, empirical counts, and immutable
outgoing link handles visible at the time of routing. Original typed
microzone occupancy and known masks are carried independently via
`bridge.adaptive_navigation`; the signed microzone salience is not recast as
a sensed vector. This is a new candidate-sidecar dialect, not a claim that
HKB 256/512D codecs are interchangeable. No Event/Fact or native write API.

Fixed width does **not** make total runtime constant: exact-compatible
circumscribed-sphere screening costs O(K*64), with K active charts in scope.
Only surviving charts receive dense metric evaluation, at most 32 per
request by default; exceeding that cap refuses the entire decision.
Candidate payload budget is 1..4. Numerical cache is derived from immutable
chart records and excluded from M digest. Dense 64x64 bases currently cost
memory; JSON snapshot and wire sizes are reported. Snapshot checksums and
structural validation protect accidental corruption, not authenticity.
Historical records grow; no eviction, quantization, ANN or compaction yet.

## Experiments and measurements

Reproduce at repository root:
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=experiments/knowledge_core_unification/vendored_frontier:experiments/relational_fiber:experiments/multidimensional_knowledge/fabric:experiments/multidimensional_knowledge/fabric/integrated:experiments/knowledge_core_unification/core:experiments/hmce/typed_atlas:experiments/hmce/ukc_bridge:.
M=experiments.knowledge_core_unification.hmce.vsa2_projector
python -m unittest -v "$M.test_semantic_atlas"
python -m "$M.atlas_benchmark" --seeds 2033 2034 2035 --noise .008 --out vsa2-atlas-held.json
```

Exploratory seeds 2027, 2030–32 and contract seed 618 preceded held seeds
2033–35. One exploratory run attempted to pin an out-of-support observation;
benchmark now counts rejected pins/transport explicitly rather than crashing
or discarding them. No threshold was relaxed. Held data simulate dense
orthogonally mixed latent neighborhoods and affine-isometric transitions with
Gaussian paired training noise std .008, not natural language or native Cortex.
Target evaluation tolerance is ambient L2 <= .10. All acquisitions are from
synthetic declared disjoint groups. Fixed random input orthogonal transform
theta is unchanged; M includes the learned chart and link state, so this is not
a demonstration that the native organism's trainable synapses changed.

**Counterfactual**: original parent relation transformed A+B through T0. Newly
witnessed B relation T1 learned only in B after a split; A link carried without
changing its coefficients. Same held cues evaluated before and after the
staged M publication; frozen M controls use the exact earlier snapshot.
Independent future birth and revision do not rewrite previous addresses.
Protection publication tests use separate observed cues; the held experiment
does not use its held A queries to set the gate. This is deliberate to expose
coverage loss rather than selecting on test. Aggregate held results:

| Metric | Value |
|---|---:|
| Changed B correct before / after | 0/192 -> 192/192 |
| Frozen M B control correct | 0/192 |
| B mean L2 before / after | 9.75827 -> .02470 |
| Protected A active output bitwise unchanged | 191/192 (one abstention) |
| Historical address + pinned relation read unchanged | 384/384 each |
| Explicit transport | 383/384; one refused; max L2 reconstruction ~2.5e-15 |
| New chart revision previous pinned addresses unchanged | 36/36 |
| Wrong-context inference / distant OOD routed | 0/192 each |
| Midpoint routed | 0/192 |
| Rejected inferred/sham update, unchanged digest | 3/3 |
| Snapshot checksum roundtrip | 3/3 |

**Composition**, separately learned first and second relations, held complete
two-step path: 384/384 outputs within tolerance, 383/384 final endpoint
neighborhoods admitted. Mean L2 .03419. Same-pairs unconstrained affine
baseline also achieves 384/384 with mean L2 .05229; same-pairs nearest
neighbor 0/384 (mean 1.51586); endpoint centroid and identity controls
0/384; reversed role order abstains, shuffled pair link refuses on all three
seeds. The affine baseline's equal success is important: this does not prove
a distinct cognitive capacity or universal VSA advantage. Its raw outputs are
uncalibrated. Numeric storage of two links 67,584 float64 bytes vs 66,560 for
two affine baselines and 524,288 for lookup pairs, **excluding** chart
metadata; actual full JSON sizes are reported separately.

**Inventory >64**, seed 2040: 70 active, separated synthetic charts using
64D views. 69/70 correct, one unknown, zero wrong routes; 4,830 coarse
rejections, 70 exact evaluations (one per query). This is a catalog
addressability test, not a proof of 70 natural-language concepts. Full
catalog ~6.37 MB JSON; one admitted chart payload ~1.88 kB JSON. Latency
is environment-dependent and recorded in the JSON report.

## Integration/qualification gaps

Prior native Stock64/contextual pilot was insufficient (13/192 admitted
Stock64, 0/192 contextual; no native typing qualification). Stage 2 does not
activate that path, conduct eventful native tests, assert learning 64 meanings,
implement factual correction/revocation or autonomously discover semantic
role names. Semantic meaning requires source review, actual observations and
future HKB authority lane. Exact witness retrieval, conflict/revoke, and
recurrent A->B->A qualification belong to the joint A/B read frame. Compare
against existing HMCE `Dictionary` and `SpaceGraph` on matched trace data
before integrating; use this layer's versioned addresses/transport to avoid
duplicating their discovery and operators. Next: source-qualified trace
acquisition and clustered real VSA vector trials, conditioned nonlinear
maps only if held residual warrants them, protected active retention tests,
then actual native memory counterfactual at frozen Theta, no activation
until it succeeds.

The old optional bridge tests are selected by module availability in global
discovery. The required pinned-overlay CI still executes both and fails if
either implementation is missing; the UKC smoke treats skips as failure,
so optional unavailable tests are not selected there. No core smoke policy
changed.
