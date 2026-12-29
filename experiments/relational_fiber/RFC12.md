# RFC-12 — Evidence-Calibrated Epistemic Credit & Adaptive Route Distillation

Status: **research, shadow-first; not a native/trainer deployment or a claim of superiority.**
Continues RFC-01–11 on the relational-fiber research branch. The goal is to
make the connectome's structure an addressable representation of knowledge,
not merely a list of weighted edges.

## 1. Factorized spatial knowledge

A canonical entity anchor is unchanged when it participates in a new role.
A binding references ordered roles and only the relevant pair interactions:

    G[i,j] = <normalize(anchor(role_i)), normalize(anchor(role_j))>
    address(facet) = [(role_i, role_j, quantize(G[i,j])) for (i,j) in facet]

`RoleGeometry` supports arbitrary named roles and selected ordered pairs,
rotation-invariant descriptors, selectable quantization resolution and partial
facets. It does not duplicate or move the anchor vectors per binding. There
is no dense node-by-node matrix. For *d* coordinates and *p* selected pairs,
computing a descriptor requires O(pd) dot-product work after normalization,
and storing its values requires O(p) scalars plus role labels. The entire
set of possible roles is not hardcoded. A Gram descriptor is not injective:
orthogonal transformations deliberately preserve it; unrelated configurations
may collide. A partial facet retrieves candidates, not proof of meaning.

The active directed link representation `RoleFiber` has three ordered
coordinates (source·target, source·cue, target·cue), relation identity, and
signed context progression. Source and target cannot be interchanged just
because the distance is the same. Fine and coarse cells support sparse
transfer. For each cell, actual accepted traversal provides separate estimates
of nominal destination, availability, redirect, geometric prediction error,
energy and a descriptive between-world uncertainty measure. This is a local
statistical memory, not biological chemistry or a calibrated path probability.

The route address separates stable geometric structure from contextual
coordinates: source-goal radial bin, ordered word of noncommuting operators,
and per-step Gram/progress signature relative to the goal. The context fiber
retains source/goal cue projections across previous-world witnesses. Records
only use *observed nominal contiguous final suffixes*. Blocked, redirected,
cyclic, conflicted, or imagined suffixes cannot be consolidated. Routes are
not identified by globally shared node IDs.

## 2. Evidence compartments and arbitration

- **Link evidence:** one distinct real traversal per source/relation per world.
  The world contributes one average per cell, not a boosted count from
  repeated feedback. A rolling window of 64 worlds, up to 224 cells per world,
  bounds prototype memory; a 4096-world replay guard bounds closed-world IDs.
- **Compute evidence:** only an actually executed secondary search yields a
  switch label and relative integration-MAC cost. Local feature addresses,
  a relation parent and a global prior estimate expected switch credit;
  fixed bounded exploration prevents complete starvation of eligible offers.
  A switch is not proven improvement in mission success. Physical action
  feedback is stored separately and only when its ledger version, source and
  relation match the issued decision. Never label an unexecuted alternative.
- **Route evidence:** at least three prior context-compatible worlds and an
  ordered signature are required for shortcut candidacy; the bank is pinned.
  At most six indexed prototypes per radial cell, a local progress prefilter,
  and one structural rebind per decision. Negative structural probe outcomes
  and first-real-action receipts independently inhibit unreliable recall.
  Rebind uses current catalog proposals and ledger; blocked/conflicting arcs,
  redirects, cycles, wrong goal, mismatched geometry, exhaustion or excessive
  marginal failure penalty reject it. A relaxed energy lower bound must equal
  the route energy, and actual continuous-state integration must complete.
  This certifies energy optimality in the current relaxed hypothesis graph
  only; it is **not** risk-cost optimality or safety. A cached path is never
  an observed edge. Every action still waits for real feedback. A failed
  rebind consumes generated/expanded/scan/integration budget before fallback.
- **Guarded residual credit:** raw nominal memories can mix incompatible
  hidden regimes. A second channel conditions residuals on the frozen
  predictive support flag and probability bin, using fine/coarse role cells;
  candidate correction is bounded to ±0.15. Observe the candidate in shadow
  on actual future feedback, separately for each cell; promotion requires
  at least 8 earlier worlds and descriptive mean Brier gain minus one
  between-world standard error above 0.005. This is a conservative heuristic,
  not a statistical guarantee or a causal mission-quality test.
  The actual default is shadow-only (`credit=False, route=False, link=False`).
  Guarded, route, credit and unguarded modes remain opt-in for experiments.

The composite checkpoint includes RFC11 learner/outcome state and RFC12
bounded memory, with canonical JSON, exact bank/revision/closed-world pin,
digest, schema validation and atomic replacement. No executable serialization.
Checksums detect corruption, not malicious tampering without an externally
pinned digest. Snapshots are frozen across a mission; old memory is not
updated during planning.

## 3. Reproducible evidence

Run with Python 3.11+ and NumPy 2.3.5 (local validation Python 3.12.16):

    python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    python experiments/relational_fiber/role_fiber_audit.py --out rfc12-role-fiber.json
    python experiments/relational_fiber/credit_audit.py --jobs 3 --out rfc12-ablation.json --checkpoints-dir rfc12-ablation-checkpoints
    python experiments/relational_fiber/credit_audit.py --guarded --jobs 3 --out rfc12-guarded.json --checkpoints-dir rfc12-guarded-checkpoints

Controlled geometry: 128 synthetic sets of 8 stable anchors, 128 dimensions,
6 role permutations per set. 12 selected pair coordinates rather than 28
all-pairs: 768/768 distinct within-set ordered bindings versus 128 distinct
symmetric set representations, 768/768 addresses preserved under joint
orthogonal rotation, 128/128 agent-only facets distinguished three agent
assignments (each repeated twice). This is an assignment/control test, not
learned semantic roles, natural language, or proof of arbitrary capacity.

Paired on-policy navigation: 3 seeds × 5 regimes × 40 worlds = 600 worlds
per series, each policy independently retains its own on-policy memory.
Hidden adjacency used only by the environment, paired task selection and
offline evaluation, never by the planner. The task generator selects
reachable pairs. No post-goal exploration in either series.
Seeds 869 were pilot-only; first ablation seeds 877/911/947 exposed erroneous
risk transfer; guarded series uses fresh 971/1009/1031.

| First ablation policy | Goal arrivals /600 | Integration MAC | Expansions | Route recalls |
|---|---:|---:|---:|---:|
| RFC11 deferred (shadow) | 405 | 7,113,032 | 17,786 | 0 |
| Credit only | 405 | 7,154,932 | 17,765 | 0 |
| Raw spatial link only | 391 | 7,267,284 | 19,570 | 0 |
| Route only | 405 | 7,102,216 | 18,395 | 44 |
| Raw full | 387 | 7,343,616 | 20,102 | 37 |

Route-only got 37 nominal first transitions from 44 actual recalled-route
requests, not 37 completed routes. Credit-only suppressed 63 events but
explored new opportunities, yielding 118 actual secondary events vs 106
baseline, without net integration saving. Raw link calibration worsened
prequential nominal Brier (e.g. 0.17337 raw vs 0.18340 candidate on the
baseline policy). Motivation for the independent guarded series.

| Fresh guarded series policy | Goal arrivals /600 | Integration MAC | Expansions | Route recalls |
|---|---:|---:|---:|---:|
| RFC11 deferred (shadow) | 387 | 6,881,316 | 17,026 | 0 |
| Route only | 387 | 6,882,668 | 17,597 | 32 |
| Raw full | 379 | 6,817,388 | 18,187 | 29 |
| Guarded link | 388 | 6,892,820 | 17,155 | 0 |
| Guarded restart | 388 | 6,892,820 | 17,155 | 0 |

Guarded link: 373 promoted matched rows on its own observed policy; shadow
candidate Brier 0.180699 vs raw 0.185354; deployed-gated score 0.185628.
Neither that gate nor +1 mission is evidence of superiority. Route-only
generated 24/32 nominal first transitions; the same number of goal arrivals
as control in both series, but more expansions and additional geometry/index
work. No speedup claim. All budgets and feedback invariants are checked.
45 exact checkpoint restorations per series, 90 total; 1,200 paired
continuation worlds, max checkpoint 1,019,068 bytes. Exact replica state and
outcomes compare byte-for-byte; no GPU or native training benchmark.

## 4. Limits and integration decision

The role design is promising as an inspectable, sparse representation; the
tested policy is not yet a production improvement. Use the shadow default.
The controlled geometry does not discover roles autonomously; an unordered
symmetric relation can still collapse, and quantization may collide. Current
coordinates are normalized dot products, not arbitrary manifold curvature.
No explicit tensor product, global semantic graph, language generation,
neural wiring changes or native runtime integration is included. The route
index is rebuilt from the bounded history once per world; report index rows,
geometry dimensions, context checks, scans and MAC separately, not as GPU
timing. Raw and guarded variants record credit and link evidence even when
their policy is disabled, for equal measurement; the shadow control incurs
measurement work not present in the stock RFC11 implementation.

Next investigate **RFC-13 — Factorized Semantic Atlas & Predictive Structural
Compression**: learn role facets from evidence rather than a fixed schema,
assign predictive utility per facet, incremental index maintenance, exact
risk-aware route bounds and compression that preserves order and semantic
distinctions. Validate with compositional generalization, role reversals,
longer tasks, explicit all-work/wall-clock accounting and independently
held-out distributions before touching the native runtime or main branch.
