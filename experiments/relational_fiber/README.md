# ZIWAGO — Relational Fiber Connectome (RFC-01)

Research-only alternative representation. Native recurrent mesh, trainer, chemical state,
generation, checkpoints and Genesis causal inference are **unchanged**.

## Hypothesis

A stable identity anchor `z_i` can participate in arbitrarily many role/context/event
fibres without relocating its underlying vector. Store an immutable anchor matrix once;
represent incidence as sparse IDs. Think of the virtual address as
`(anchor_id, role_id, event_id, context_id)`, not a physical 3-D location.

* Exact role kernel: K((r,i),(s,j)) = [r=s] dot(z_i,z_j), equivalent to the
  sparse direct sum e_r ⊗ z_i. No dense N×R×D array is required.
* Optional compact binding: B_r(z) = signed_permutation_r(z); its inverse is exact
  for a single binding, but event sketches sum multiple bindings and are **lossy**.
* Role-conditioned conjunction: minimum over queried roles of the best
  within-role cosine in the same event. Keep exact incidence and source/polarity/
  conditions/status separate. Multiple fillers per role are supported.
* Exact lookup is intersection of context-scoped postings, with conditions and
  explicit status filters. Both negative and positive records may be returned;
  these are receipts, not proof. Native conflict/causal arbitration must remain
  authoritative. Fuzzy candidate scores are not probabilities.
* Independent learned relation atlas: infer dependencies among relation operators
  from observed cycle residuals in free relation coordinates. The nullspace projects
  to a shared translation chart. A new world's observed edges place anchors, and
  relation offsets propose missing destinations. Entity names are shuffled; no
  hidden coordinate labels or withheld edges enter learning/calibration.

A single generic distance is symmetric and cannot express direction, causality,
role identity or negation by itself. Typed, event-scoped incidence + directional
operators are required. Relation geometry is an index/hypothesis, not a truth engine.

## Relation to existing ZIWAGO

At pinned revision 696c56466253edc8117c8ef17ed668a579e908b9,
[Genesis Engine](https://github.com/GitMaxer/lane1beta/blob/696c56466253edc8117c8ef17ed668a579e908b9/ziwago/cortex/genesis_engine.py#L308)
has exact assertions and a mixed 64D training pole (line 521); its conductance
does not establish truth. RFC uses separated role coordinates instead of a
single superposition for exact lookup. Future adapter must retain edge IDs,
source, observed_at, causal_kind, conditions, status and conflict IDs; apply
native _eligible_edges at read time and revalidate stale candidate receipts.
Do not equate syntactic subject with semantic agent, or edge polarity with
the absence of an endpoint. RFC is not connected to the native implementation.

Mesh recurrent_targets and corresponding weights remain the physical
delivery graph. A future candidate proposer can prioritize bounded local
rewiring via virtual fibres, under native evidence, metabolic budget, paired
replay and rollback. No geometric proposal should directly modify synapses.

## Run

```sh
python -m pip install numpy
python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
python experiments/relational_fiber/audit.py --out rfc-audit.json
```

Audit compares:
- reversed agent/patient pairs against a role-blind bag and a strong exact
  typed index; the latter is expected to match RFC exact accuracy;
- partial geometric and lossy sketch retrieval at 64/128/256 dimensions;
- noisy, previously unseen anchor queries (semantic candidates, never exact receipts);
- packed numeric payload vs independently materialized per-incidence vectors,
  including equal incidence/offset bookkeeping (NOT actual Python RSS,
  checkpoints, GPU memory, or comparison against sparse native mesh);
- scale up role count without changing anchor bytes;
- transfer from two labelled training grids to a new shuffled 7×7 grid using
  only a randomly selected spanning tree; evaluate every withheld edge and
  every absent boundary transition against independent axes and observed-only.

## Limits and next research gates

The supplied role labels and vectors are synthetic; role discovery, lexical
grounding, language quality, native GPU cost and trainability are untested.
The reference geometric retrieval scans the relevant postings/component; it
does not claim asymptotic or kernel speed gains. Compact role permutations
are deterministic, not trained, and sketches suffer interference/collisions.
Entity identity resolution, lifecycle, persistence, native conflict handling,
nested events and continuous context are future integration work.

The atlas supports additive/commutative relation systems only. The grid family
is intentionally compatible; unique offsets do not establish true missing
edges in arbitrary environments. Contradictory observed cycles, source or
target collisions, collapsed directions and disconnected anchors abstain
where detected. A compatible sparse graph can still have unobservable missing
or blocked transitions. All proposed unseen links remain geometric_candidate.
Next: learned noncommutative operators, mixed-curvature charts, held-out graph
families, open-world calibration, emergent role binding from native recurrent
activity, and native paired evidence before promotion to main.

## Background

- Whittington et al., The Tolman-Eichenbaum Machine (Cell, 2020),
  https://doi.org/10.1016/j.cell.2020.10.024 — transfer structural knowledge.
- Smolensky, tensor product variable binding (1990),
  https://doi.org/10.1016/0004-3702(90)90007-M — role/value factorization.
- Sun et al., RotatE (2019), https://arxiv.org/abs/1902.10197 —
  relations as geometric transforms. RFC-01 is a ZIWAGO-specific engineering
  combination of known principles, not a claim of first discovery.

## RFC-02

[Emergent Multidimensional Role Geometry](RFC02.md) adds an unlabeled
predictive projection, local role-bank plasticity, independently confirmed
append-only role birth, and a continuous role-fibre kernel. Its dedicated
audit is `role_audit.py`; the original RFC-01 audit remains a regression gate.

## RFC-03

[Dynamic Contextual Manifolds](RFC03.md) adds positive-definite context
charts, low-rank metric interpolation, independent confidence and novelty
gates, reversible access/energy modulation, and replay-protected local
metric revisions. Run `manifold_audit.py` in addition to RFC-01/02.

## RFC-04

[Noncommutative Relational Geometry](RFC04.md) adds evidence-fitted low-rank
directed operators, norm-bounded reversible/dissipative mode selection,
RFC-03 metric frame transport, ordered reusable path compilation,
operator-cycle hypotheses and independent interior observation checkpoints.
Run `transport_audit.py` along with all previous audits. Predicted destinations
remain geometric candidates; native training, physical wiring and main are
untouched.

## RFC-05

[Recurrent Geometric Path Integration & Evidence-Gated Planning](RFC05.md)
adds bounded multi-hypothesis search, cached optimistic reverse potential,
external observation receipts with sticky conflicts, one-action-at-a-time
recurrent planning, optional separately budgeted availability inspections,
and evidence-checked route engrams. Run `planning_audit.py` along with all
previous audits. The stronger inspection interface is optional and not a
native capability. Traversal-only planning cannot guarantee viability.

## RFC-06

[Predictive Relational Affordance & Hierarchical Geometry](RFC06.md)
adds evidence-trained contextual availability/nominal/recovery estimates,
risk-guided bounded planning, sticky prequential loss monitoring, a
budget-certified adaptive nearest-two index, and exact observed-edge
portal overlays with a confirmed-only RFC-05 controller adapter. Run
`affordance_audit.py` with all previous audits. Predictive costs remain
hypotheses; no remote sensor, native wiring, or guaranteed viability.

## RFC-07

[Continual Affordance Plasticity & Adaptive Hierarchical Connectome](RFC07.md)
adds a bounded prequential expert bank, evidence-driven refitting and recall,
shared geometric features, local witnessed topology repair, region cover
birth/merge and a recurrent confirmed-only adapter. Run
plasticity_audit.py after RFC-01–06. All retained edge evidence stays
scope-pinned; no native wiring or biochemical/language claim.

## RFC-08

[Active Epistemic Geometry & Autonomous Experience Acquisition](RFC08.md)
adds pooled prequential evidence, world-grouped fit/selection/calibration
from actual traversal receipts, leverage/disagreement/cell-coverage ranked
frontiers and adaptive optional experience quotas. One recurrent ledger,
no remote sensing or reset after goal arrival. Run `epistemic_audit.py` with
all previous audits. Returnability is evaluated, not guaranteed; research
only, no native wiring or training change.

## RFC-09

[Return-Constrained Epistemic Navigation & Evidence-Balanced Context
Memory](RFC09.md) adds a bounded evidence-scoped reverse Pareto return atlas,
conditional blocked/nominal resource reserves, recurrent tours with actual
recovery, world/cell-balanced expert evidence and fit-only replay, bounded
context engrams, and optional post-mission local route arbitration.
Run `return_audit.py` with RFC-01–08. Unknown redirects can defeat
reservations; abstention and reduced acquisition volume are measured
separately. Research only; native code and main unchanged.

## RFC-10

[Mission-Integrated Epistemic Foraging & Persistent Context Consolidation](RFC10.md)
adds evidence-deficit arbitration among bounded goal-directed route
alternatives, a probationary slot with qualified context protection,
prequential world-balanced failure correction and observed post-goal
nonreturn feedback. Run `mission_audit.py` with RFC-01–09. The extra search
and deliberate route changes are separately measured; neither greater
coverage nor improved mission success is guaranteed. Research only.

## RFC-11

[Event-Triggered Epistemic Intelligence & Persistent Connectome Memory](RFC11.md)
adds a bounded pre-search local event gate and baseline-first deferred
secondary search under remaining compute budgets, along with versioned
atomic checkpoint/restore of the protected expert bank, receipt replay,
world-balanced tournaments, risk memory and replay-prevention state.
Two independent paired audits check event/compute trade-offs and exact
continuation across real disk restores. No native or in-flight trainer change.

## RFC-12

[Evidence-Calibrated Epistemic Credit & Adaptive Route Distillation](RFC12.md)
adds sparse ordered role-pair addressing, geometric link parameter memory,
separately credited search and physical receipts, verified transferable
ordered route engrams, shadow-calibrated residual promotion, and persistent
composite checkpoints. Controlled high-dimensional binding and two paired
navigation audits exercise transfer, ablations and exact restoration.
Raw policy transfer regresses on shifts; guarded and recall policies remain
experimental, shadow-only is the default. No native or in-flight trainer change.

## RFC-13

[Factorized Semantic Atlas & Predictive Structural Compression](RFC13.md)
adds evidence-selected role-pair coordinates, compact reversible quantized
address lookup from shared anchors, independently calibrated contextual
operators and autonomous compact refits, copy-on-write RFC12 memory indexing,
and optional exact risk-cost route certification. Separate compositional,
scale, autonomous-drift, navigation and controlled certificate audits verify
behavior and exact checkpoint continuation. Native/trainer/main untouched.

## RFC-14 — autonomous multiscale morphogenesis

See [RFC14.md](RFC14.md). Extends RFC13 with prior-failure-gated structural
probing, independently calibrated new pair/wedge/triangle topologies,
immutable sparse versions and receipts, explicit multi-filler projection,
and a matched fixed-topology / linear-only / actual RFC13 audit. Opt-in
research only; no native wiring or trainer changes.

## RFC-15 — contextual semantic genome

See [RFC15.md](RFC15.md). Exact migration of quiescent RFC14 charts into
content-addressed functional genes, frozen-module recombination with
independent calibration and matched free-coordinate refit, compact-to-dense
mutation fallback, bounded archive/resident separation, and past-only
noisy-context retrieval. Opt-in research; no native wiring or trainer changes.

## RFC-16 — counterfactual contextual arbitration and genome homeostasis

See [RFC16.md](RFC16.md). Opt-in paired closed-world credit for cue versus
persistence using the existing two-resident budget; bounded hot/cold
functional indexing with probationary recall and retained structural
evidence; exact affine gene certificates with independent verification,
periodic checks, and revocation. RFC15 checkpoint migration preserves the
inner bytes. Separate matched-policy, capacity-control and alias audits;
no native wiring, trainer or main changes.

## RFC-17 — evidence-guided functional modularization

See [RFC17.md](RFC17.md). Adds opt-in shared scalar subspace execution
for nonproportional genes, exact-rational residual envelopes, distinct
closed-world paired certification, per-use re-audits and revocation.
Transfers frozen source directions via independent output decoders,
with matched whole-gene and free-coordinate controls and canonical
materialized gene lineage. Source RFC16 state remains intact. Separate
controlled execution and learned-archive transfer audits; no native,
trainer or main changes.

## RFC-18 — adaptive semantic operators and recurrent compositional credit

See [RFC18.md](RFC18.md). Pins persistent source readout geometry,
learns calibrated residual affine transforms with reusable frozen
directions, composes ordered recurrent paths, and assigns terminal
paired credit to grouped version alternatives. A prior-only soft
mixture handles a single ambiguous action group. Matched dense,
hard-context, persistence, actual source-readback and held-out lexical
role-binding controls; exact observation-journal replay. Research only;
no native wiring, trainer or main changes.

## RFC-19 — adaptive compositional semantic manifolds

See [RFC19.md](RFC19.md). Bounded multi-group assignment beam and
grouped alternate trajectories, shared prefix evaluation, two-axis
prior credit, persistence shrinkage and fast evidence-triggered veto.
Frozen RFC18 banks and exact endpoint-journal replay; actual common
UKC source/occurrence bridge, not native trace authority. Independent
normal and abrupt-shock controls retain negative evidence. Opt-in only.

### RFC20 — source-qualified positional semantic operators
[RFC20](RFC20.md) · [prospective protocol and deviations](RFC20_PREREGISTRATION.md)
Learns a norm-preserving factorization of action and hop position from
paired evidence, with indexed vs shared-power hypothesis selection.
Blue archived projections + constructed labels; detached candidate only.
Actual UKC source-only capture bridge in
`../knowledge_core_unification/operator_position/`.

### RFC21 — native trajectory-grounded semantic operator plasticity
[Research implementation](../knowledge_core_unification/native_trajectory/README.md)
Strict pinned native archive frame ingestion and detached source-conditioned
physical residual learning, independent wrapper/entity hold and protected
shadow updates; no native authority. Dedicated RFC21 raw archive CI job.
