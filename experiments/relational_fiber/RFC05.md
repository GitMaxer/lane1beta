# RFC-05 — Recurrent Geometric Path Integration & Evidence-Gated Planning

**Status:** isolated research prototype; synthetic CPU graph evidence, not
native neurogenesis, language grounding, causal proof or execution authorization.
Builds on RFC-01–04 without modifying their code or the physical connectome.

## Two coupled levels of planning

1. **Discrete candidate topology.** In one pinned metric frame, canonicalize
   immutable RFC-01 anchors and apply independently fitted RFC-04 relation
   operators to each anchor. An edge candidate requires an isolated nearest
   endpoint within the empirical one-step radius (plus .005 slack) and a
   competing endpoint gap greater than twice that radius. Ambiguous/colliding
   candidates are absent, not invented. Cache local proposals once per scope;
   this is not a cache of verified availability.
2. **Continuous path integration.** For selected ordered hypotheses, propagate
   actual measured transient state through the RFC-04 operators without
   intermediate anchor snapping. Propagate E' = L_r E + e_r and compare each
   state to its discrete candidate. Report contiguous confident prefix,
   endpoint residual, radius and inconsistent/uncertain/budget status. The
   empirical radius is not a simultaneous probabilistic guarantee. A
   hypothetical route can extend beyond its confident prefix, but it never
   becomes observed truth; an uncertain first unknown transition can only be
   requested as a probe with no claimed expected endpoint.

The catalog scope pins world, epoch, bank snapshot, frame fingerprint,
anchor IDs and bytes, available action labels/costs and slack. The frame is
fixed **within one episode**; explicit rebind is needed for a new frame or
environment epoch. All coordinate lineage is caller supplied.

## Search and energy

For path p, minimize J(p) = sum(action energy) + lambda * (# unobserved edges).
Costs are positive. Pareto labels retain steps, unknown count and energy and
may retain separate first actions to produce diverse hypotheses. Bounded
best-first search returns candidates rather than a proof that no real path
exists. Inactive/missing geometric proposals can still be inspected/probed
through known reachable frontiers. Observed allowed edges override the model
even if its numerical integration disagrees; blocked/conflicted edges are
excluded. There is no implicit inverse or unobserved shortcut.

A reverse shortest-energy potential is computed on an **optimistic relaxation**:
all geometric candidate arcs plus observed redirects; ignore blockage/conflict
and uncertainty penalty. This contains the current proposal search graph, so
the energy potential is admissible *on that graph*, not a claim about the hidden
world. A bounded LRU cache keys by goal and additional observed redirect arcs.
A new redirect invalidates the potential; merely blocking a proposed arc
does not invalidate the lower bound. If a potential budget cannot cover the
build, use zero heuristic. Dijkstra is a strong matched comparator.

Budgets: catalog nodes, pair scans and estimated numeric contraction MACs;
search steps, energy, unknown edges, expansions, generated arcs/labels, reverse
potential arc scans, continuous integration MACs, and session-wide work, receipt
and attempt counts. Precomputation scans and cache hits are reported separately
from search expansions. The catalog scans N x N x R pairs (bounded) and stores
O(N R) proposals plus canonical anchors; no N x N matrix is retained. Cost
models count numeric dot-product-like operations and scans, not actual GPU
cycles, wall time, all scalar work or memory RSS.

## Independent observation and active sensing

- The append-only evidence ledger accepts externally attested receipts
  only via explicit input APIs. A receipt records source, relation, outcome,
  destination, scope, observer and independent event/request IDs. Replayed
  IDs, operator fitting/calibration events, stale scope/unknown IDs, and
  exhausted budgets are rejected. Contradictions mark a sticky conflict.
  Rebinding clears current edges but retains spent IDs. Receipt identity is
  not authentication or proof of independence. A caller must supply trustworthy
  observations and explicitly advance world epochs when transitions change.
- The **traversal-only recurrent controller** requests precisely one action;
  waits for matching feedback with an observed state and uncertainty; updates
  actual state from that measurement, including unexpected destinations; then
  replans. Default probes disabled. Invalid feedback leaves the pending
  request and prior state untouched. Measurement uncertainty is bounded and
  checked against the declared anchor. A goal is reported observed only
  when actual feedback has reached the goal (or a trusted initial observation
  already equals it). Search itself never calls an environment API.
- Optional **active inspection** uses a stronger, explicitly enabled sensor
  capable of reporting availability/destination of one specified edge without
  moving the current state, including a remote node reached via already
  attested prefixes. Only the next unknown edge of the selected plan, or
  a known-reachable frontier edge, is requested. Distinct inspection
  receipts record "available" vs "blocked" (not a fabricated traversal).
  Requests and sensor energy are separately budgeted. Inspect until a complete
  evidence path is ready; then run the ordinary confirmed-only controller.
  Readiness is not goal achievement. If the sensor is unavailable, use
  traversal-only mode; an irreversible hidden trap cannot be ruled out.
  No such availability sensor is implemented in native ZIWAGO.
- A route engram compiles only a previously executed successful contiguous
  traversal with supporting event IDs, matching expected/observed destinations,
  and bounded observed per-step and composed endpoint residuals. Blocked
  no-ops are omitted. A later edge conflict, changed scope or lost support
  invalidates the cache. An engram accelerates the numerical transform, not
  execution permission, and does not infer a macro edge.

## Experiments

Five seeds (17, 41, 97, 121, 171); per seed eight new worlds per regime,
24 nodes in 24 dimensions, two noncommuting quarter-turn action generators
fitted only from 600 one-step training and 260 calibration pairs per relation.
160 worlds, 280 tasks: two reachable goals per clean/blocked/redirected world
and one unreachable isolated goal per isolated world. Task selection uses
hidden reachability only in the evaluator (conditions positive tests on
initial reachability and prefers shortest distance >=3). No hidden adjacency,
goal path or simulator callback is available to the planner. Regimes:

- clean: same operator family;
- blocked: independent 23% directed edge blockage;
- redirected: 23% blockage, then 13% conditional redirect among remaining
  transitions; actual destination can differ from operator prediction;
- isolated: block incoming edges to a goal, start elsewhere.

All controllers use 48 traversal-attempt budget, stationary deterministic
worlds, supplied anchor/cue/action identities, independent noisy observations
with bounded .002 canonical uncertainty, and matched observation information
within each comparator pair. The static plan runs its original sequence
without replanning. Frontier-only chooses observed-reachable unexplored
edges without geometric prioritization. Dijkstra replans with the same model
and costs but no reverse potential. For the inspection comparison both
policies have the SAME remote sensor and at most 48 inspection calls;
only ranking differs. Inspect then execute confirmed edges. No free oracle
queries are supplied to any policy. All attempted traversal and independent
sensor calls (including failure) are counted separately.

### Results (local CPU, NumPy 2.3.5)

102 unit tests (25 new), all five RFC audit programs passed.
Proposal cache: 7584/7680 correctly identified, 96 abstentions, zero wrong
in the clean operator family; blockage/redirect availability is *not* predicted.

| Scenario | Tasks | Static | Frontier traversal | RFC-05 recurrent traversal | Matched Dijkstra | RFC-05 active inspection | Frontier with same sensor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 80 | 80 | 80 | 80 | 80 | 80 | 80 |
| Blocked | 80 | 41 | 52 | 66 | 66 | 80 | 80 |
| Redirected | 80 | 23 | 53 | 69 | 70 | 80 | 80 |
| Isolated (unreachable) | 40 | 0 | 0 | 0 | 0 | 0 | 0 |
| Reachable total | 240 | 144 | 185 | 215 | 216 | 240 | 240 |

Traversal-only **missed original 90% coverage gate**, 215/240 = 89.58%.
All 25 failures ended at states from which the evaluator independently
verified the goal was unreachable. An action can enter an irreversible
hidden trap. No threshold adjustment can establish safe traversal from
geometry alone. The extension adds a stronger explicit sensing interface;
its independent acceptance gate is >=95% reachable success and zero false
readiness. Both sensor policies achieved 240/240; geometry reduces sensing
cost, not accuracy relative to the equal-information sensor baseline.

| Reachable tasks only | RFC-05 active geometry | Uniform-cost confirmed frontier + same sensor |
|---|---:|---:|
| Inspections (sensor queries) | 1505 | 4368 |
| Actual traversals | 1097 | 1068 |
| Total external calls | 2602 | 5436 |
| Successful goals | 240 | 240 |

65.54% fewer inspections, 52.13% fewer total calls; not a wall-clock or
physical energy claim. In 40 isolated-goal episodes the active mode requested
1840 inspections, executed zero movements and returned zero false readiness.
Unreachable exploration remains expensive. Traversal-only mode had 192
blocked attempts and 55 geometry-disagreeing successful transitions on
reachable tasks, zero attempts of known blocked/conflicted actions and zero
repeated probes of known edges. 215/215 previously completed goals replayed
using only confirmed edges (998 total actions, no fresh probes or blockage).
184/215 witnessed successful chains met the stricter numerical route engram
criteria; redirects can prevent compilation.

### Search optimization and larger product worlds

Across reachable 24-node tasks the A* variant expands 1372 labels vs 3390
for Dijkstra (same optimal candidate cost; 59.53% fewer expansions).
Cold potential builds also scan 22656 arcs; warm recomputation has 0 scans
on all 240 repeated queries. This is not a single-query speedup.

Three additional 576-node, 32-dimensional clean product worlds: two sets
of independently fitted noncommuting operators acting in disjoint subspaces,
four action labels, 900/360 training/calibration pairs per operator.
The generator uses two 24-element rotation groups, a fixed nondegenerate
seed vector and randomized ambient axes. 6912/6912 one-step proposals match
hidden targets. Eighteen held-out queries of shortest length 7–9: optimal
candidate costs match independent graph BFS and Dijkstra. A* expands 1910
vs 7817 labels (75.57% fewer); cold reverse potential 82944 arc scans,
warm reverse potential 0 scans. Six actual recurrent runs reach the goal
in shortest action count. Each larger catalog performs 1327104 pair scans
and 42771456 estimated contraction MACs to build, so amortization matters.
No claim of scaling to arbitrary graphs, sparse-native memory superiority
or native throughput.

## Next gates

- Native signal integration, real sensor provenance and availability, online
  scope/epoch invalidation, probabilistic environment and partial observability.
- General learned goal/destination concepts and unknown action discovery
  (action IDs and starting/goal anchors are currently provided).
- Bounded hierarchical route engrams, cached potential repair and sparse/ANN
  proposal indexes rather than quadratic pair scan, with exact audit controls.
- Context switches within episodes and role-specific operator transitions.
- Independent held-out naturalistic tasks, paired replay, latency/RSS/GPU and
  metabolic cost measurements before native promotion. Main and training
  runtime remain untouched.
