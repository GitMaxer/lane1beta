# RFC-14 — Autonomous Multiscale Semantic Morphogenesis & Sparse Predictive Wiring

**Research implementation.** This is an opt-in RFC13 extension, not a change to
native Genesis, physical recurrent synapses, language generation, trainer, main,
CUDA, or chemistry. The results are controlled synthetic evidence.

## 1. Stable anchors, plastic relational coordinates

RFC13 factored the geometric descriptor into typed role-pair coordinates but
could only refit the same facets after a change of predictive law. RFC14 keeps the
canonical identity anchors and stable role schema; a versioned wiring may learn
a different **coordinate system on top of them**.

For normalized anchor u and role group A, write c_A = mean(u for u in A).
A primitive p_AB is the quantized dot of c_A and c_B, decoded with the pinned
quantization step. This is the mean of every cross-filler cosine. For singleton
bindings it is exactly RFC13's quantized dot. Group cardinality and membership
stay in explicit incidence records; the centroid is a temporary projection,
never a relocated identity or exact semantic address. Roles are still distinct
even if a scalar dot coincides.

Three geometric scales are implemented:

- Primitive: one role-pair coordinate p_AB.
- Wedge: product p_AB * p_BC of two incident relationships.
- Triangle: product p_AB * p_BC * p_AC of all three sides.

Each motif is a canonical tuple of pair IDs, not a dense vector for every role
combination. Products preserve sign and can discriminate patterns that have no
linear predictive marginal. This is nonlinear **relational composition**, not
causation, general hypergraph isomorphism, or a full tensor-product binding.
The products are commutative; role-pair labels distinguish their components.
RFC04 ordered operators are still necessary for noncommutative transitions.

For R roles, P=R(R-1)/2 primitives, at most 4*C(R,3) wedge/triangle
candidates are enumerated, with a deterministic hash-ranked retained catalog
(max 1024 motifs). There is no all-P-squared pair-interaction matrix.
At R=8 the bank is complete (28 + 224); at R=32 only 1024 of 19,840
possible motifs are retained, plus all 496 primitives. A missing motif is not
discoverable in this version. No arbitrary disjoint/cubic/higher-degree
products are included.

Explicit multi-filler bindings allow up to 16 different anchors per role.
Ordering of filler IDs is canonical. Groups are supplied by the caller, **not**
inferred from ambiguous RFC02 outputs. No grouping is allowed to silently
resolve role ambiguity. The group cosine projection can collide and lose
dispersion details; the underlying references are preserved.

## 2. Sparse compiled predictive wiring

Each immutable wiring contains a selected set of at most 12 features (singles
or motifs), whose primitive closure is at most 24 pair IDs, a normalization,
and a small affine predictor. Its semantic role snapshot, schema, weights,
calibration losses, and parent digest define the version digest.

A portfolio holds up to four versions. A compiled union evaluates each named
primitive dot and each monomial once per event across all shadow experts.
Each expert consumes only its own feature subset. Shadow work counts against
the runtime; it is not free. The classifier is not a native synapse scheduler.
No dense coordinates are measured on an ordinary issue step.

The initial RFC13 promoted atlas converts algebraically into singleton
wiring. RFC13 loss is target-standardized; for the initial reliability
threshold use its conservative raw-MSE upper bound (maximum target variance
times standardized loss). Later candidates record raw world-balanced MSE.

Each world has exactly one immutable issued ticket, pinning model digests,
event IDs, scope, and predictions. Feedback must match the exact ticket
and complete event set. The current actual future can only affect the next
ticket. Worlds and events are bounded and replay-protected (4096 worlds,
65536 events); no live-ticket checkpoint.

An expert is considered reliable on closure if its actual error is at most
max(4 * calibrated MSE, .20 * its frozen-null error, 1e-12).
These are chosen engineering thresholds, not statistical confidence intervals.
Two independent matching world votes switch active expert or suspend.
An abstaining prediction is explicit; audit costs it using the original
model's frozen null. An independently calibrated birth can be active from the
next world directly.

## 3. Autonomous morphogenesis after novelty

1. All-expert failure on a **closed** world authorizes probing the following
   world. At issue, capture full quantized pair measurements for at most 128
   prefix events. Reuse the compiled sparse dots; measure only omitted
   coordinates for this probe prefix. No current feedback can retroactively
   authorize probing or select which rows to measure.
2. Keep probe rows only if that world also fails all experts. A reliable
   world clears the failure block; the active wiring keeps running.
3. After 10 separate failed probe worlds: fit on 4, select on 3, calibrate
   on 3. Equal total weight per world, irrespective of the number of events.
   No target/regime/true-feature metadata enters geometry.
4. Build a train-only standardized residual pursuit path over single
   coordinates and the bounded motif bank. Refit the sparse predictor at
   each step. Selection chooses a single candidate against the best refit
   of existing topologies; tie-break and complexity cost are deterministic:
   selection MSE + .002*selection_null*(feature_count + .25*primitive_count).
5. Independent calibration requires >10% improvement over the best
   incumbent and fit-only null, plus >10% improvement over the fit-only null
   in **every** calibration world. A new topology must additionally beat
   the selection-chosen fixed-topology refit by >10%, or be a strict subset
   with MSE no more than .005*null above that refit. This latter gate is
   structural pruning/noninferiority, not a test of statistical significance.
   Calibration sees only the frozen chosen candidate, fixed comparator, and
   incumbents; no retuning or alternate candidate on calibration failure.
6. Discard the dense block after each attempt. On acceptance append a new
   immutable version, retaining all predecessors for recurrence. Record
   added/removed features (pruning is local to the new route), parent,
   independent partition IDs, raw per-world losses and hashes of each
   discarded evidence receipt. An identical-topology operator refit is
   also possible. There is no destructive merge or global deletion of
   old knowledge.

At most four versions; no additional probing when full. On novel failures
the portfolio may abstain rather than overwrite existing knowledge. Bounded
catalog and buffer imply no universal ability to discover all relations.
Checkpoint restores immutable arrays, replay guards, voting, pending probe
buffer, and birth certificates; validates lineage, disjoint certified world
partitions, calibration gates, candidate/parent link, and canonical SHA256
bytes. Hashes commit to evidence but cannot prove truth or authenticity of
an untrusted rehashed checkpoint. Earlier raw probe blocks are intentionally
not retained. The source of actual future receipts must be trustworthy.

## 4. Controlled experiment

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/relational_fiber/morphogenesis_audit.py --out rfc14-morphogenesis.json --checkpoint-dir rfc14-checkpoints
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/relational_fiber/morphogenesis_scale_audit.py --out rfc14-kernel.json --checkpoint-dir rfc14-checkpoints

Python 3.12.16 and NumPy 2.3.5 locally; CI Python 3.11. Anonymous role
assignments are provided. Each event's anchor vectors realize an independent
signed positive-definite Gram matrix, with common joint rotation; generator
outcomes include Gaussian noise. This intentionally separates pair signs
and makes pure product dependencies testable. It is not a native activity
role-discovery or text benchmark. Pilot seed 1297 excluded from results;
unit test seed 1291 separate.

| Hidden law | Actual generating features |
|---|---|
| A | Three primitive pair coordinates (initial RFC13 fitted on independent A worlds) |
| B | Three different primitive pairs, disjoint from A |
| C | One incident-pair product and one triangle product, no direct linear term |
| D | One A primitive with changed coefficients; strict pruning opportunity |

Each 8-role seed (1301/1327/1361) sees 118 fresh worlds, 80 events/world, in
A -> B -> A -> C -> B -> D -> C -> A order. Learners see anonymous events,
geometry, and later observed futures, never phase flags. Comparison
includes fixed original, actual RFC13 CompactAtlasPlasticity, a matched
RFC14 fixed-topology mode, and a matched RFC14 linear-growth mode allowing
new primitive pairs but disabling motifs. All adaptive scores are prequential:
issued prediction or original frozen null on abstention.

### Matched 8-role stream (354 worlds, 28,320 events)

| System | Mean world MSE | Active worlds |
|---|---:|---:|
| Frozen RFC13 starting atlas | 2.249052 | 354 |
| Actual RFC13 compact refit | 1.094630 | 132 |
| RFC14 fixed-topology ablation | 1.137999 | 171 |
| RFC14 linear growth (no motifs) | .915607 | 198 |
| RFC14 full morphogenesis | **.671575** | **273** |

Full morphogenesis reduces MSE by 38.65% vs actual RFC13 and 26.65% vs
linear growth on this specific stream, at greater probing/shadow work
than the compact refitter. It exactly discovers every generator feature in
all three seeds: B three new primitives; C one wedge and one triangle
(5 primitive measurements); D one retained primitive. All nine births
pass separate calibration, including three pruning births. No old version
bytes change. Independent fresh readback after all births: known-regime
best archived expert MSE .001158–.001721 (retrospective oracle, NOT the
online predictor).

| Phase | Full RFC14 | Linear-growth ablation | Fixed-topology ablation | Actual RFC13 |
|---|---:|---:|---:|---:|
| A (incl. returns) | .400933 | .294656 | .210111 | .190708 |
| B (incl. returns) | .780879 | .697713 | 1.593246 | 1.593246 |
| C (incl. returns) | .780688 | 1.799669 | 1.764268 | 1.798403 |
| D | .713017 | .713017 | .773253 | .514345 |

The full system is worse on returning A/B compared with some simpler
controls because it carries more experts and needs two prior-world votes.
First unseen change requires a failed world plus at least 10 probed worlds;
not instantaneous intelligence. Phase D is not a win on online MSE against
actual RFC13; the benefit demonstrated is reduced local wiring cost.

Dot measurements across the full stream: 382,000 vs 792,960 for dense
all-pair measurement (51.83% fewer, **including** probes); plus 46,800
mathematical motif multiplications (not CPU instruction count).
Fixed-topology modes use still fewer dots but miss structural laws.
Training is not free: 252 candidate features, 100,800 fit/select feature
rows per 8-role proposal, 3,024 residual scores (12 pursuit steps), 57,600
bytes peak numeric block per proposal (codes and future arrays only).

### 32 role scaling (seed 1381, 32D anchors)

46 additional worlds, 3,680 events, A -> B -> A -> B. Linear topology shift
only, no claim of high-order motif discovery at scale. All three new
primitives recovered from 496 pair coordinates. 1 successful birth.
Full MSE .675795 vs 1.150128 actual RFC13/fixed; active 37/46 vs 18/46.
411,920 vs 1,825,280 dense pair measurements (77.43% reduction including
probes); steady union 6 of 496 (98.79% fewer measured coordinates).
1,520 candidate features, 608,000 fit/select feature rows, 18,240 residual
scores, 806,400 numeric probe block bytes. Ratio is not whole-graph
memory savings. The candidate design arrays and ridge operations cost
more than the stored compact route.

### Negative and persistence controls

Four unrelated-noise streams, 23 additional worlds each, 8 proposals
rejected, **zero false births**; this is a limited synthetic negative
control, not a universal false-positive bound. All 132 periodic restores
are byte/prediction/receipt-identical to continuous replicas, 30 include
nonempty evidence buffers; final checkpoint max 121,067 bytes.
Group control verifies explicit multi-filler cross-mean equality,
singleton parity and joint rotation invariance for one controlled case.

282 unit tests (8 new); no older RFC regressions detected locally.

### Steady-state kernel microbenchmark

Five repeat CPU timings of 400 fresh events per seed, **same frozen experts
and identical prediction arrays**; only dense all-pair vs compiled union
measurement differs. No learning, ticket bookkeeping, native execution,
or timing thresholds in CI. At 8 roles, union 10–11/28, local speed ratio
1.20–1.31x. At 32 roles, union 6/496: median 65.40 ms dense vs
15.02 ms sparse, 4.35x for this substage. All 1,600 output rows exact.
A dense implementation that already prunes equivalent coordinates would
not pay the dense benchmark's extra measurement cost.

## 5. Next research gates

This is bounded predictive feature morphogenesis, not complete semantic
knowledge or new physical neuronal wiring. It does not update original
canonical anchors, infer role cardinality, encode arbitrary high-order
operators, or guarantee truth. No claim of improvements to natural-language
learning, speech, GPU, or energy consumption in native ZIWAGO.
Main and trainer remain untouched.

Next: **RFC-15 — Contextual Semantic Genome & Evidence-Guided Topological
Recombination**. Investigate composable modules shared across charts,
evidence-guided merge/recombination, capacity-aware retirement and revival,
and faster pre-outcome context recognition. Compare at matched compute,
with unreliable contextual hints and actual observational language windows,
before any native wiring promotion.
