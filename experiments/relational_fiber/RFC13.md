# RFC-13 — Factorized Semantic Atlas & Predictive Structural Compression

**Research implementation.** Geometry, synthetic prediction and contextual
plasticity verified; no natural-language or native/GPU training claim.
Complements RFC-02 and RFC-12 without modifying the native/trainer/main code.

## 1. Factorized spatial representation

An entity retains one canonical anchor in a world. RFC02 `RoleBank` uses
directed past activity to infer opaque role IDs, not lexical role labels,
anchor identity or participant row position. An atlas binding must cover the
entire pinned role schema one-to-one; ambiguity, unsupported roles, and
duplicate occupancy cause abstention. The current implementation does
not represent multiple participants per role. Larger-scale controls use
**provided anonymous role assignments**, not emergent role discovery.

For R inferred roles, define U as the shared normalized canonical anchors.
The full relational descriptor has P=R(R-1)/2 ordered-role pair coordinates:

    G[i,j] = <U[role_i], U[role_j]>
    code[i,j] = round(G[i,j] / quantization_step)

The dot product is symmetric but its role pair label is retained. It is
joint-rotation invariant away from quantization boundaries. The full Gram
descriptor itself is not semantic identity, nor injective for arbitrary
configurations. Canonical anchors and their IDs remain in their world store;
bindings are references, never copied full anchor coordinates.

`PairSchema` compiles immutable selected-pair plans. Inference computes only
the K learned interactions, O(R+Kd) on normalized anchors, plus the small
K-by-target predictor. Initial training evaluates all P pairs, and the dense
ridge comparison costs more when P grows. The stored descriptor payload is
logical int16 coordinates (2K bytes vs 2P), not whole Python heap size,
shared anchors, model memory or the entire connectome.

## 2. Learning the structure

`fit_atlas` trains world-balanced multi-target ridge predictors and a
nested sparse pursuit path. Each successive facet is chosen by its
training residual correlation across future channels. Select the smallest
model retaining a specified fraction of dense-validation skill on
**independent selection worlds**. A separate independent calibration
partition checks predictive improvement against the null and retention of
dense skill. Promotion is refused if the signal cannot be supported.
The dense fallback is diagnostic, not permission to deploy unsupported
predictions. Fit, selection and calibration event/world IDs are disjoint;
all rows within an individual world share its total training weight.

No true informative-pair labels enter selection. No held-out future enters
role inference or prediction. The synthetic actual future values are
explicit outcomes of the generator, not physically witnessed facts in the
native system. Role inference uses its own RFC02 fit/calibration partitions.

## 3. Exact structural readback

`ReversibleAtlasIndex` uses a compact coordinate key and immutable anchor
references. It does not duplicate omitted Gram coordinates. Compact key
collisions expand into a bounded candidate bucket. Equal canonical ordered
references in the same store prove equal descriptors; other candidates are
checked on every omitted coordinate. An over-budget bucket returns an
explicitly incomplete answer, never a false exact result. Store scope and
role schema are enforced, and the anchor store normalizes once.

Exactness is **relative to the full quantized address**. It does not
preserve unquantized float values in the compact code nor identify
semantically equivalent objects. Omissions are computed lazily from the
shared anchors; their information is not destroyed. Query dots are compared
against a full-address hash index, not an unfair all-node scan.

## 4. Contextual operators separate structure from dynamics

An operator consumes only selected facet codes. A changed causal law can
invert the future while all anchor coordinates and all role pair locations
stay fixed. Therefore even a perfect topology is not sufficient for
universal prediction.

`AtlasPortfolio` pins immutable competing models and computes the union of
their selected facets once for all experts. A live ticket freezes predictions,
scope, event IDs and active model. At world closure the actual future labels
are matched exactly; two independent world votes are required to switch,
or suspend predictions when all experts fail against their own null.
No current-world future selects a current-world expert.

`CompactAtlasPlasticity` starts with **only the original operator**.
All-expert failure triggers collection of compact past-address/actual-future
rows, at most 256 rows per world; four failed worlds fit a new operator on
the *same* facets, and three separate failed worlds calibrate against the
best incumbent and a null. Release requires relative gain; rejected or
accepted support blocks are discarded to avoid repeated tuning on the same
calibration group. At most four models; replay limits enforced. No regime
flag or reversal labels are provided to the controller. Existing structure
and models are retained, and later regimes may recall old operators.

Atlas, portfolio and compact failure-buffer snapshots use canonical bounded
JSON, SHA256 and explicit role-bank snapshot pin. Pinned checksums detect
corruption, not unauthenticated malicious rehashing. RoleBank itself is
supplied by the caller, not duplicated in the atlas checkpoint. Live tickets
cannot be serialized. Portfolio and compact buffer resumes are compared
against uninterrupted replicas.

## 5. Incremental RFC12 index and route objective

`IncrementalFiberMemory` is an opt-in RFC12-compatible copy-on-write
derived index. Immutable previous-world snapshots remain valid even after
the next update. Only deposited/evicted world batches change tuple values;
affected route cells rerank. Bounded history, ordinary evidence feedback,
exact checkpoint bytes and prior-memory semantics are preserved. Derived
index reconstructs from existing RFC12 checkpoint on restore. Counters
include shallow dictionary entries, tuple references and route-rank inputs;
they are not CPU instruction counts.

`RiskCertifiedPlanner` optionally replaces the energy-only relaxed bound
with reverse Dijkstra on the current catalog/ledger hypothesis graph,
using exactly the baseline risk-weighted additive objective:

    energy + unknown_penalty * number_of_unknown_edges + sum(frozen_risk_costs)

Observed arcs override proposals; blocked/conflicting arcs excluded.
Cost-nonnegative unconstrained optimum bounds any budget-constrained path.
A feasible route matching it and passing the existing continuous integration
check is optimal in the **current hypothesis graph for that objective**.
No proof of real-world success, risk probability, or identical tie-breaking.
Cache pins ledger object/version, risk snapshot and goal; construction and
relaxation scans are charged to the remaining quota. Failure returns to
ordinary search. The stronger check is not enabled by default and may cost
more than ordinary search. RFC12's original method is unchanged except for
an overridable energy-bound hook.

## 6. Reproducible evidence

Python 3.12.16 locally with NumPy 2.3.5; Python 3.11 in Actions. Single BLAS
thread. Pilot data is not in final results.

    python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    python experiments/relational_fiber/semantic_atlas_audit.py --out rfc13-atlas.json --checkpoint-dir rfc13-atlas-checkpoints
    python experiments/relational_fiber/atlas_scale_audit.py --out rfc13-atlas-scale.json
    python experiments/relational_fiber/atlas_plasticity_audit.py --atlas-dir rfc13-atlas-checkpoints --out rfc13-plasticity.json --checkpoint-dir rfc13-plasticity-checkpoints
    python experiments/relational_fiber/compression_audit.py --jobs 3 --out rfc13-navigation.json --checkpoint-dir rfc13-navigation-checkpoints
    python experiments/relational_fiber/risk_certificate_audit.py --out rfc13-risk-control.json

### Structural role and composition (seeds 1103/1129/1151)

All three independently fitted RFC02 role banks discover 8 opaque roles.
In the composition test each unseen world contains the previously withheld
joint positive configuration of two relevant pair signs. Both individual
signs occurred in training. In the 1,728 test events, 1,451 have complete
unambiguous inferred roles (83.97% coverage); conditional prediction is
scored only on those bindings. Role rows correctly identified 13,516 of
13,824 including abstentions (97.77%). This is synthetic activity-role
discovery, not a linguistic-role induction result.

Each atlas recovers exactly 6 relevant pairs of 28. Mean world-balanced MSE
averaged across three seeds:

| Model | IID future | Unseen composition | Reversed causal law |
|---|---:|---:|---:|
| Learned atlas, 6 | .004493 | .005516 | 8.891128 |
| Dense, 28 | .004633 | .005657 | 8.887959 |
| Fixed first 6 | 1.766234 | 2.669788 | 2.555745 |
| Random 6 | 1.683996 | 2.457433 | 2.883842 |
| Highest variance 6 | 1.734173 | 2.639898 | 2.638755 |

Reversed loss is intentionally large; a good static operator is worse than
a weak one under inversion. No claims of universal semantic generalization.

Exact index: 4,353 stored binding/role variants; 1,451/1,451 exact queries,
16 compact collisions verified, no over-budget queries. Dense coordinate
payload 243,768 bytes; compact 52,236 bytes (78.57% fewer). Query dots
40,628 -> 9,410 including omitted-coordinate verification.

### Scaling with provided role assignments (three independent seeds)

| Roles / dim | Full pairs | Selected | Atlas test MSE | Dense test MSE |
|---|---:|---:|---:|---:|
| 16 / 128 | 120 | 6 | .002818 | .003921 |
| 32 / 256 | 496 | 6 | .003364 | .025789 |
| 32 / 128 | 496 | 6 | .003174 | .023494 |

All three recover all 6 generator interactions. 960/960 exact queries.
At 32 roles, descriptor payload 496 -> 6 scalar coordinates (98.79% reduction).
Measured local prediction loop (320 events, median of three repeats) at
32/256: approx. 32.7 ms vs 152.8 ms dense (4.7x for this CPU microbenchmark).
Measured times are machine-specific, not predicted native/GPU speedups.
The dense fit has many uninformative pairs under this deliberately sparse
synthetic law; not a universal advantage over other models.

### Contextual plasticity and persistence

A separately calibrated reversed expert and prior-world portfolio on 96
fresh worlds reduces average fixed-original MSE 4.389912 -> 1.727526.
Retrospective best expert oracle .004876 is *not* attainable without current
future feedback; 9 switches, 12 exact portfolio restorations.

More demanding autonomous stream: 168 fresh worlds, original -> previously
unknown reversal -> original -> reversal. Starts only with original expert;
all three seeds birth one new independent operator from compact past evidence.
147/168 worlds have active predictions; 21 abstain. For all worlds use the
original model's frozen null on abstentions, not zero loss.
Average fixed-original MSE 5.132789 -> active-or-null MSE 1.181889
(76.97% reduction on this stream). On covered worlds only:
4.605502 fixed vs 1.096793 active. The initial unseen reversal causes lag and
errors; no instantaneous detection. 42 exact compact-state restores, of
which 3 have a nonempty failure/calibration buffer. No phase label enters
operator birth/arbitration.

### Actual RFC12 recurrent planning (seeds 1163/1181/1201)

600 paired reachable-task worlds, five drift phases. Reference and
incremental-shadows used common event IDs. 1,200 exact immutable view
comparisons (two paired comparisons per world), 45 exact RFC12-compatible
checkpoint restorations, identical goal arrivals and policy records
excluding indexing work measurements.

| Mode | Goals /600 | Integration MAC | Expansions | Potential scans | Route recall |
|---|---:|---:|---:|---:|---:|
| RFC12 deferred | 409 | 7,197,192 | 17,308 | 68,537 | 0 |
| Incremental shadow | 409 | 7,197,192 | 17,308 | 68,537 | 0 |
| Energy route RFC12 | 409 | 7,197,192 | 17,888 | 68,537 | 37 |
| Risk-certified route RFC13 | 409 | 7,197,192 | 17,888 | 71,978 | 37 |
| Exact restart | 409 | 7,197,192 | 17,888 | 71,978 | 37 |

31/37 recalled first transitions nominal; not full-route success.
Incremental history scan 572,470 -> 17,955 added/evicted world row visits;
including tuple/map entry copies and rank inputs gives 426,748 counted
entry operations. Local reference indexing time .473 s; incremental begin
.0067 s + updates .0755 s (about 5.75x for indexing substage only). Policy
search work unaffected. Max recurrent checkpoint 1,021,376 bytes.
Risk certificate accepted all 37 naturally recalled cases; more scans, no
mission-level acceleration. Targeted adversarial control with imposed costs:
24 equal-energy wrong-risk shortcuts rejected, every fallback matches the
baseline risk objective. This uses synthetic support/cost injection to
exercise the mechanism, not 24 physical failures.

274 unit tests (12 new). 99 exact periodic restores across recurrent
index, portfolio and autonomous compact state; plus 3 standalone atlas
snapshot roundtrips. No timings tested as hard CI thresholds.

## 7. Deployment limits and next step

No native CUDA, trainer, main, language generation, biological chemistry,
or GPU optimization was changed. Do not equate role Gram compression with
compression of all knowledge or lossless raw vectors. Hidden distribution
changes may invalidate learned facets as well as operator weights. The
autonomous refitter can change only weights, not discover a new facet
topology after birth; a change in truly relevant pairs requires new
independent atlas fitting. The initial training still enumerates the pair
space; role-inference coverage remains incomplete. All mechanisms remain
research modules; RFC12 shadow behavior unchanged by default.

Next RFC-14: **Autonomous Multiscale Semantic Morphogenesis & Sparse
Predictive Wiring** — detect when the topology itself becomes inadequate,
incrementally grow/split/retire facets using independent future evidence,
learn sparse higher-order relational motifs and role multiplicity, verify
new/old atlases concurrently across semantic shifts. Integrate with
observational language training only once matched evidence warrants it.
