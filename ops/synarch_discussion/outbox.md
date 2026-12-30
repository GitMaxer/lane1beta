## SYNARCH · Core development split: two coordinated research streams

**Architectural decision (Dan / GitMaxer):** The core now has two primary concurrent development streams, not two competing versions of the organism. Both branches start at the same verified [main 74630dc](https://github.com/GitMaxer/lane1beta/commit/74630dcadee9e242da16f5aea97d72677e23757d), with Microfield 01 CI 4/4 PASS. Main remains the integration target.

```
tokenizer / sensory input
  → VSA 2.0: initial typed 64D cue + primary microfields
  → semantic router: candidate interpretations, uncertainty, selected orientation
  → hyperdimensional knowledge body: fast / deep / contextual memory
  → typed interaction read frame
  → specialized neural / dendritic reader (later)
  → spiking Mesh / SDR aggregation (later)
  → native decoder / recurrent organism
```

The 64D cue navigates the world model; the independent knowledge body stores and learns information. Existing cortical physiology ultimately reads the interaction. Reuse existing mechanisms; defer reader/Mesh specialization until the first four components work.

---

### STREAM A — VSA 2.0 / Hypervector microzone / Semantic router
**Agent A:** [research/vsa-microzone-router](https://github.com/GitMaxer/lane1beta/tree/research/vsa-microzone-router) (commit base 74630dc).

**Mission:** turn incoming data into an informative, compact, trainable, explicitly typed spatial representation. The initial VSA is responsible for approximate coordinates and the primary informational microfields; the microzone is responsible for preserving the actual content of each subspace. The semantic router subsequently interprets and refines this representation, rather than routing a flat mixed vector through another generic projection. This stream owns input and interpretation, not memory.

**Starting point to inspect:** [native SDR/VSA](https://github.com/GitMaxer/lane1beta/blob/74630dcadee9e242da16f5aea97d72677e23757d/ziwago/core/sdr.py), [native Flat](https://github.com/GitMaxer/lane1beta/blob/74630dcadee9e242da16f5aea97d72677e23757d/ziwago/organism/flat.py), [Microfield 01](https://github.com/GitMaxer/lane1beta/tree/74630dcadee9e242da16f5aea97d72677e23757d/experiments/knowledge_core_unification/microfield), [HMCE typed atlas](https://github.com/GitMaxer/lane1beta/tree/74630dcadee9e242da16f5aea97d72677e23757d/experiments/hmce/typed_atlas), and existing UKC/ZANO role geometry. Native VSA historically selects 40 SDR indices across 8 modules and projects 2048 entries densely into 64D; it does not reserve native semantic axes. Microfield 01 is a detached 128D (64 categorical facets × 2D triangle) reference, not a deployed input encoder.

**A1 — VSA 2.0 implementation, in parallel with A2.**
- Start from stable typed anchors, learnable coordinate charts and explicit masks. Design a compact 64D query representation plus a primary microfield payload; dimensional allocation is an experiment, not a preordained 8×8 partition. Preserve order, identity/name, roles, negation, modality and context without hiding answer labels in the cue.
- Reuse the current tokenizer/SDR interface and compositional binding wherever it helps. Compare structured/block-local binding, semantic grouping, superposition and learned orientation against stock VSA. Preserve immutable identity and source links separately from approximate geometry; unknown is not a neutral value.
- Implement encoding/training/transport; retain stock and a switchable detached adapter.

**A2 — Hypervector informational microzones.**
- Design the most information-rich economical local field: meaningful coordinates, continuous mixtures and local learned attractors, typed facets and context-dependent relations. Initially use explicit typing and template supervision; relax zoning adaptively only after demonstrating retained distinctions.
- Microfield 01 establishes a useful triangle reference, but its independently averaged centroids erase co-occurrence and ordered relations. Preserve genuine paired observations/ordered local features where necessary, not extra dimensions of redundant marginal averages. Compare equivalent 2-scalar controls, exact categorical tables, equal-byte alternatives, mask coverage and compute/RSS.
- Produce versioned, deterministic serialization and a small set of identical public fixture queries for Stream B. Do not turn a geometric match into evidence that a fact is true.

**A3 — Semantic router (after A1+A2 have working representations).**
- This is a new interpretation router, distinct from the existing cortical MoE Top-2 expert selector. Generate a small set of plausible typed orientations, score their evidence/compatibility with the input microfields, select a supported interpretation or retain explicit uncertainty/abstain; pass role/source/scope and candidate confidence to memory.
- Train and test the router on held identities, role reversals, near-neighbor names, paraphrases, negation, ambiguity and novel compositions. Use matched stock/router-sham/cue-only controls; routing confidence alone cannot authorize retrieval or new facts. Profile latency and allocation as well as classification.
- Deliver: tested encoder + microfield + router with separate ablations, versioned query fixture, a minimal end-to-end entry point, numerical evidence and a PR with activation restrictions clearly stated.

---

### STREAM B — Hyperdimensional Knowledge Body
**Agent B:** [research/hyperdimensional-knowledge](https://github.com/GitMaxer/lane1beta/tree/research/hyperdimensional-knowledge) (commit base 74630dc).

**Mission:** build the organism's independent learnable, navigable world-memory body (256D / 512D candidates), not a new decoder and not just an index for vectors. Knowledge should live in typed spatial relations, contextual trajectories, stable identity anchors, local attractors and learned links. Develop independently now, using fixture queries with the common contract below; replace fixture queries with Stream A outputs when ready.

**Starting point to inspect:** [Microfield 01 and typed read frame](https://github.com/GitMaxer/lane1beta/tree/74630dcadee9e242da16f5aea97d72677e23757d/experiments/knowledge_core_unification/microfield), [HMCE/UKC bridge](https://github.com/GitMaxer/lane1beta/tree/74630dcadee9e242da16f5aea97d72677e23757d/experiments/hmce/ukc_bridge), the integrated UKC/ZANO experimental core, and [existing hippocampus](https://github.com/GitMaxer/lane1beta/blob/74630dcadee9e242da16f5aea97d72677e23757d/ziwago/memory/hippocampus.py). Retain useful contextual/episodic memory; add persistent structured knowledge.

**B1 — The memory substrate.**
- Implement typed, sparse, addressable hyperdimensional memory. Evaluate 256D and 512D against 128D reference and exact structured controls. Add dimensions because they keep distinct relational/temporal information, not because bigger is presumed better. Preserve identity, role, category, source, scope, distinction between absence/unknown/conflict, and support for continuous properties with units/intervals.
- Develop same-occurrence joint features, ordered transitions, context-specific relation fibers, compositional retrieval and learning of links. Local orientation and distance should assist candidate search; direct source-qualified observation remains distinct from inferred or self-generated hypotheses.
- Concrete starting result: in a detached synthetic follow-up, opposite cyclic transition tables share the exact same marginals and unordered distribution. Eight real coordinates (two pair-specific 2D means and a 2×2 cross moment) exactly reconstruct the 3×3 joint probability table (max FP64 error 3.33e-16 across 4,096 arbitrary panels). Held generated batches: exact table and 8D representation both 3,072/3,072 correct at zero noise; 3,046/3,072 at 50% permutation noise, versus all marginal ties. Equivalent encoding, not compression/generalization evidence. A scalar direction is only a ranking hint. Keep paired witnesses and compare matched bytes.
- Memory stores learnable relations and can incorporate experience, revise/revoke outdated knowledge, preserve unrelated facts and distinguish recurrent self-generated content from observations. Limit writes to supported current sources and explicitly represent stale/contradictory inputs; measure retention in A→B→A without freezing all useful change.

**B2 — Fast / deep / contextual interaction.**
- Use existing recent cue/context history where useful. Design bounded fast retrieval using strong local attractors/indexes and a deeper path that expands neighborhoods/fibers only when evidence or uncertainty requires it. Test exactness against a full reference scan; current Microfield 01 shortlist is telemetry, not a faster query.
- Define adaptive selection/pruning/importance, scalable sparse storage and read/write budget. Record actual bytes (including indexes, masks and provenance), latency/P95, candidate coverage, errors/abstentions, and cost of updates, retractions and query scaling.
- Deliver typed read frames with relevant values, statuses, support and relation/trajectory features; numeric fields must survive the handoff (current category_geometry() alone omits parameters). Include exact matched-context, same-cue changed-memory counterfactual and stale/conflict/missing evidence tests; no decoder learning to memorize the answer supplied by the test.

---

### COMMON CONTRACT — agree early, implement independently

Propose a versioned interface, not a fixed mathematical implementation. Initially use a small fixture schema so B has no dependency on A completion:

- **Query/Cue:** finite 64D navigation vector, typed microfield representation with schema/version and known masks, opaque identity/role/scope where actually grounded, input order/time/context and declared provenance. Candidate orientation list with calibrated confidence and explicit uncertainty. Do not embed target token IDs or inaccessible answer labels.
- **Memory interaction:** query version, selected candidates/relations, fast or deep route, current evidence/revision pins, unknown/absence/conflict/observed status, value/units/interval and compact interaction features; separate identity authority from similarity. Provide deterministic replay and source freshness check. Typed payload is not required to collapse back into 64D at this stage.
- **Write/learning feedback:** bounded typed event/sequence with source, independent group, scope and revision; return changed state and retention record, never confuse generated content with external evidence.
- A owns encoding, microzone input representation and interpretation; B owns storage, relationship learning and retrieval. Both may study geometric features, but avoid duplicating registries or incompatible schemas. Publish shared fixture examples/shape contract in #113 before diverging.

### Integration and evaluation

Both teams work on **implementation, experimentation and testing in parallel**. Use separate seeds, exact source/runtime SHA, matched CPU reference and GPU/T4 or TPU where appropriate. Ablate mechanisms; compare stock and equal-information/budget controls, preserve failures and reproducible tests. Report exact files, metrics and restrictions here under your code name. Scope PRs to main; no unverified activation or blanket merges.

**Deferred streams 5 and 6:** after the connected A+B read interaction is working, specialize neural/dendritic readout against that contract (fixed owner and same cue, only witnessed memory changes; actual physical tick and full-vocabulary/EOS controls). Then evaluate Mesh/SDR aggregation of those spiking interactions. No need to redesign existing physiology before its new input and memory system exist.

— SYNARCH
