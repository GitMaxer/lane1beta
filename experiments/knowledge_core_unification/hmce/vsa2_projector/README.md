# ZANO / VSA 2.0 — Evidence-Calibrated Typed Microzone Projector (Stage 1)

**Research/vsa-microzone-router**. Detached, read-only experimental classifier;
not a new memory, semantic identity registry, native decoder or production grant.
Base: main `e21f0cb24a883749340c5f1c8e00e31f7bf3786c`.
Parallel work remains unmodified:

- `multidemensionalHMCE` `7d386cfe9a90190399185b5f4ce17c4825842556` — learned microzone arrangement.
- `multidemensionalHMCE2` `858850f8f3d4930beabe4bb1ee9ba8b88809bc75` — local 256/512 payloads; Stage 2 separate charts.
- `research/hyperdimensional-knowledge` `2bdd5ce40b32da921e18af34a8faabc1713b65fd` — HKB read, sparse learned operators, fact/prediction/navigation distinction.

## Scientific claim

The information-typing boundary is **one stable axis address per canonical
HMCE category** with a local learnable triangular distribution. A signed scalar
cannot distinguish explicit neutrality from disagreement between opposite poles.
The project's 64D nomenclature refers to 64 categorical addresses: it is not a
claim that the underlying 64 triangles contain only 64 scalar degrees of freedom.
Each simplex has two independent continuous coordinates, plus a separate mask
and optional ordinal depth. No feature or dimension expansion creates information
not present in the observations. More complementary, reliable evidence can improve
recoverability; exponential knowledge capacity is not claimed.

Input: one or more named untyped numerical 64D views (e.g. actual VSA BPE
stimulus, independently measured sensor or relational observation).
A specialist requires the exact named inventory seen during fit. No missing
view is zero-filled. Additional charts must be observed; no synthetic
256D/512D chart is invented by the classifier.

For each of 64 axes independently:

1. Supervision is named and sparse: omitted = unsurveyed; explicit
   `Annotation(None)` = reviewed but insufficient evidence. Neither is negative
   polarity. Explicit negative/neutral/positive weights form a simplex.
2. Fit-only group-balanced centering/scaling and ridge heads learn observability
   and full barycentric occupancy. Each group contributes total weight one.
   A separate normalized ordinal head learns levels only from explicit labels.
   Shared categories in a family do not compete through a softmax.
3. At calibration, candidate gates use a fixed grid of observability thresholds
   and a fit-only feature support box/norm. On independent declared groups,
   count a group as bad if **any accepted** observation is withheld or its
   total-variation occupancy error exceeds 0.20. Default empirical group risk
   <= 0.10, >=12 accepted groups and explicit withheld controls. Grid selects
   max accepted groups then lower empirical risk then lower threshold. Group
   labels are caller assertions, not a proof of independence. This is a
   selective empirical calibration, not a distribution-free confidence bound.
   Without adequate evidence the model abstains, and may admit zero axes.
4. Predict returns immutable candidate occupancy, known-mask, raw observability
   score (not truth confidence), separate optional ordinal prediction,
   per-axis empirical calibration risk and reasons. A head can be calibrated
   without receiving any ordinal grant. Unknown has no hidden microzone.
   Exact feature duplicates and group/identity overlap across fit/cal are rejected.
   Fit/cal fingerprints and safe JSON numeric state are available; loading a
   state is not cryptographic proof of provenance.

The old qualified-label classifiers have different category names (e.g. lacuna
vs gap); no positional alias is permitted. Canonical schema fingerprint matches
HMCE2's newline-joined SHA-256. Canonical axis identities are not rotated.

## Integration boundary

`router_sidecar` carries complete triangle and mask, not just lossy signed cue.
`Proposal.to_microfield` uses actual SYNARCH geometry. Signed cue is
positive mass minus negative mass; (0,1,0) and (.5,0,.5) share cue 0 but differ
geometrically. HKB's salience cue instead uses non-neutral mass for ranking.
Candidate HKB v1 request carries all admitted triads and **uncertain=true**;
v2 only carries the subset with caller-supplied observed levels. Grounded
scope, time, provenance and role orientations must come from the caller.
No HKB Event/Fact constructor or memory write is exposed. The HMCE2 local
Typed64 adapter similarly requires explicit observed levels and independently
supplied reliability. Learned level predictions never substitute for observed
levels; calibration error never substitutes for reliability. If these contracts
are not on main, imports are deferred. The exact pinned implementations are
tested in a separate namespace overlay, not copied into this branch.

The downstream semantic router must preserve per-axis mask/triad and independently
qualify identity, source and role. Dendritic D1–D7 channels and MESH SDR are not
the eight category families; do not directly map them by index. A candidate
sidecar can inform an experimental route/readout only after matched native evidence
and readout reachability; native physiology, energy, state, credits and rollback
remain stock. RFC32 trust arbitration is a future causal qualifier, not a source
of labels. This branch does not modify native runtime or trainer.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=experiments/knowledge_core_unification/vendored_frontier:experiments/relational_fiber:experiments/multidimensional_knowledge/fabric:experiments/multidimensional_knowledge/fabric/integrated:experiments/knowledge_core_unification/core:experiments/hmce/typed_atlas:experiments/hmce/ukc_bridge:.
M=experiments.knowledge_core_unification.hmce.vsa2_projector
python -m unittest -v "$M.test_projector"
python -m "$M.benchmark" --seeds 2027 2028 2029 --out vsa2-synthetic.json
python -m "$M.native_probe" --assets /path/to/stock/assets --out vsa2-native.json
```

Synthetic latent recovery, not language performance: 640/224/224 independent
generated groups per seed, all 64 surveyed axes. Independent noisy orthogonally
mixed signed, neutral-mass and depth/observability views are generated from
latent answers to test identifiability, not acquired from the organism.
Four predeclared arms (one 64D, two 64D, three 64D scalar vs triadic) plus
shuffled-label and gross OOD controls. Count all held proposals, false
acceptance on withheld facets, coverage, TV, ordinal failures (>5 levels).
Seed 2026 was exploratory; ordinal ridge was reduced from .06 to .003 after
calibration failed; new seeds 2027–29 held for the revised design. These are
independent simulations, not external test datasets. Calibration selection
and held evaluation are separate; report null results alongside positive ones.

Native input-only CI: exact current Flat on disposable CPU 2x128 owner, SHA-checked
full GPT2 tokenizer (only vocabulary/merges; no pretrained model weights).
Actual `compute_stimulus_vec64(encode_text(text))`, zero physiology ticks,
no training of native weights, no token targets. Four authored categories,
fit/cal/test disjoint noun inventories and phrase families; groups are scenes,
within-split templates shared so independence cannot be claimed. Explicit
negative and mixed assertions and reviewed withheld cases; no synthetic ordinals.
No native speech, G3, GPU, biological dynamics or general-language claim.
If full assets unavailable or hashes differ, fail without a substitute.

## Next stages

- Independent annotated corpus across all 64 categories with multilingual,
  paraphrase, negation, contradiction, compositional role, temporal and
  provenance challenges; abstention audited against explicit surveyed unknowns.
- Learn category-specific nonlinear local metric / local plasticity and
  independently qualified sensory, relational and recurrent views, measure
  information gain versus equal-byte controls and challenge unidentifiable views.
- Carry qualified candidate masks and source-bound cues into actual router +
  256D/512D HKB read receipts; matched stock vs candidate vs scrambled mask/
  scalar ablation; verify reachability, physical D1–D7/MESH response, metabolic
  cost, retention and rollback. No promotion before native causal verification.

## Stage 1b — directed contextual VSA input (experimental)

The stock Flat stimulus is a weighted aggregate of token vectors, with only
limited position modulation. Before asking the HKB to store richer semantics,
test whether the typing boundary preserves compositional order.

`contextual.py` obtains two **derived** 64D views from already observed stock
token hypervectors: fixed relative-position bipolar binding and directed
adjacent-token binding using a cyclic permutation and elementwise multiplication.
These are not independent witnesses, learned roles, HKB charts, or facts.
Missing transition observations fail closed; a separately calibrated stock-only
specialist is required for a one-token input. A native test uses the same
authored split and four matched arms:

- stock64 (baseline);
- contextual192 (stock + role-position + directed transition);
- scrambled_order192 (same stock and same token multiset; only derived views
  permuted deterministically from the source fingerprint);
- repeat_stock192 (equal width, no new information; ridge penalty multiplied
  by three to preserve the stock objective under replicated standardized features).

The probe records the exact source/token-vector receipt digest, token count,
temporal codec event count if available, and actual pre/post native chemistry
and cortex clocks. Any physical-clock advance aborts the input-only experiment.
Temporary input caches/telemetry may change on the disposable owner; no native
weights, trace training, memory state or persistent checkpoint is modified.
Local tests guarantee order-sensitive view construction, not semantic benefit.
A null/marginal result on the authored corpus is an explicit result, not a pass
to enable the downstream native router.

### Stock64 measured baseline

CI run [52844262872](https://github.com/GitMaxer/lane1beta/actions/runs/52844262872),
commit `ec1ef519a499a040760e27000628f1330fc0ab3b`. Both GPT2 tokenizer
SHA checks passed. The two full-stock input-only seeds yielded:

| Seed | Admitted axes (of 4) | Held known coverage | Selective risk | Raw triad TV |
|---|---:|---:|---:|---:|
| 8311 | 2 | 13/96 | 0/13 | .37422749 |
| 8317 | 0 | 0/96 | undefined (no accepted) | .34782749 |

This is a technical CI pass but **not a native semantic qualification**.
The classifier abstained on all axes in one seed. The contextual extension is
a measured follow-up hypothesis rather than a claimed fix.

## Stage 2 — Versioned Adaptive Semantic Atlas

See [SEMANTIC_ATLAS.md](SEMANTIC_ATLAS.md) for the detached evolving-space
catalog, immutable versioned addresses, calibrated space birth/refinement/split,
learned distributed chart links, protected publication gate, and frozen-input
synthetic counterfactual/composition evidence. Stage 1 typing and its native
qualification status remain unchanged. No HKB or native writer is introduced.

## Stage 3 — Experience-Driven Semantic Morphogenesis & Hyperdimensional Grounding

See [EXPERIENCE_MORPHOGENESIS.md](EXPERIENCE_MORPHOGENESIS.md): bounded
unlabeled experience discovery, protected automatic splits, 256/512D
shared coordinate superposition with conditioned joint retrieval, and
a read-only candidate frame. The actual Flat input-only follow-up is separate
from synthetic geometry; no HKB facts or native weight/state writes.

## Stage 4 — Adaptive Role Binding & Metabolic Hyperdimensional Resonance

See [METABOLIC_RESONANCE.md](METABOLIC_RESONANCE.md): distinguish ambient
coordinate width, intrinsic geometric rank, discrete category/level inventory
and access cost. Numerically guarded squared Euclidean routing and pairwise
kernels, coactivation-trained role subspace placement, 256/512D orthogonal
superposition/FWHT decoding, immutable layout revisions and explicit
ATP/Ado-budget deferral. No runtime or HKB authority change. Stage 3 actual
Flat input verification completed but admitted zero held semantic candidates;
Stage 4 must not hide that negative result with faster arithmetic.

## Stage 5 — Evidence-Calibrated Intrinsic Geometry & Native Readout Qualification

See [INTRINSIC_GEOMETRY.md](INTRINSIC_GEOMETRY.md). Independent fit/select/cal/held,
local rank and metric selection, group-risk qualification, refusal on
distribution shift, anonymous paired direction candidates, measured-unit
path-cost selection and actual disposable Flat SWR apical readout probe.
The candidate sidecar never grants HKB/native memory write authority.

## Stage 6 — Causal Semantic Composition & Self-Organizing Metric Topology

See [CAUSAL_COMPOSITION.md](CAUSAL_COMPOSITION.md). Qualified ordered
factorial operators, conditional inverse, immutable directed hyperedge
topology, independently calibrated two-hop paths, budgeted navigation,
snapshot retention and Stage4 acquired coordinate readback bridge.
Native input/physical diagnostic runs in disposable Flat; no HKB/native
write authority and no claim native semantic qualification.

## Stage 7 — Event-Aligned Native Composition & Evidence-Gated Relational Credit

See [EVENT_RELATIONAL_CREDIT.md](EVENT_RELATIONAL_CREDIT.md): final-source
MESH event attribution with complete same-state factorial + repeat receipts,
independent directional calibration, protected-nullspace cue correction and
fresh measured residual verification. Native pilot uses actual Flat physical
frames and Coincidence SLL feature path, no plasticity or knowledge writes.

```bash
MOD=experiments.knowledge_core_unification.hmce.vsa2_projector
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v "${MOD}.test_event_credit"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m "${MOD}.event_credit_benchmark" --seeds 2101 2102 2103 --out stage7-held.json
```
