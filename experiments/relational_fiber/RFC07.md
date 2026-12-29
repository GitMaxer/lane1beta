# RFC-07 — Continual Affordance Plasticity & Adaptive Hierarchical Connectome

**Status:** isolated research prototype, continuing RFC-06. Fixed canonical
anchors, labeled relations, supplied context field and trusted receipts.
No native wiring, GPU acceleration, chemistry or language claim.
Previous RFC-01–06 code untouched.

## 1. Continual affordance plasticity

RFC-06 learns calibrated estimates of availability, nominal outcome, and
bounded return3; its failure monitor is sticky within a ledger.
RFC-07 does not relax that ledger's evidence or revive old conflicted arcs.
Instead it keeps a bounded bank of frozen RFC-06 experts across new worlds.
No hidden phase or task label enters the feature inputs.

A world ticket binds an empty, fresh evidence ledger, catalog and cue.
Before observations, score each source/action pair for every resident
expert. Shared geometry features (three learned operator applications)
are computed once per pair, then scored by scalar heads. The immutable
issued snapshot is compatible with RFC-06 AffordancePlanner. All unknown
edge costs are soft; known blocked/conflicted edges remain excluded.
When no expert is active, all head probabilities abstain and search falls
back to RFC-05. A recent smoothed prevalence is exposed for scoring, never
as permission or a fabricated edge.

At finish labels come from AffordanceSample.from_evidence on observed
initial and optional contiguous recovery receipts. Each initial key and
event can be used once; all used ledger event IDs (even unused labels and
initial state observations) are spent across worlds. Conflicted selected
trials reject the batch; no assertion of truth from signatures alone.
The same world cannot re-enter the stream. Cancelled tickets also spend
world/IDs and age the tournament. Bounded replay registry exhausts
fail-closed; not a Bloom filter and not unbounded learning.

For expert e, before fitting on world w compute

    D(e,w) = mean over labeled rows [(p_e-y)^2 - (p_recent-y)^2]

where missing expert predictions use that exact same recent prior. Labels
have empirical equal weight within a world; world-level loss averages
have equal weight across worlds, not iid confidence intervals. Recent
prior is Laplace-smoothed from the preceding four nonempty world batches
by relation and target. The target return3 is a bounded recovery-policy
outcome conditional on actual traversal, as in RFC-06.

The tournament uses the most recent four world scores per expert. Eligible
experts require all four sufficiently supported scores (>=24 labeled rows
per world), mean relative-to-prior improvement >=.015 Brier points,
and mean coverage >=.20. Promote best eligible model, with .015 advantage
hysteresis versus an eligible incumbent. Two consecutive scored-world
mean excess loss >.035 suspends current expert immediately, clears its
tournament window and prevents same-update resurrection. Four consecutive
undersupported/cancelled worlds also suspend; missing rows age the window
rather than allowing stale evidence to extend forever. Stronger in-session
RFC-06 evidence-monitor remains active in navigation. All thresholds are
engineering heuristics, not statistical guarantees.

### Continual training & consolidation

The last 16 nonempty world batches form a chronological window: eight
fit, four model selection, four calibration. Reuse RFC-06 regularized
logistic heads and independent grouped gates (min_bin=16/min_worlds=2
for this smaller recent window). Each candidate has **zero** tournament
observations at birth, and cannot participate in planning until newly
observed future worlds support it. Old world windows may overlap between
training runs; within each run partitions are disjoint, and the next
tournament never uses a training world. The seed expert is protected;
up to three additional experts retained, least recently used non-active
expert evicted on capacity. No model averaging, no hidden context ID,
no automatic discovery of new relations.

Default compute policy: train at most once per eight completed world
revisions, and only when prediction is suspended. Compare against identical
periodic (train_when_stable=True) policy on the same receipts. This is a
simple evidence-driven metaplasticity scheduler, not a physical metabolic
model. Report repeated fit sample rows (not unique observations), expert
pair scores and shared feature applications/estimated operator MACs
separately. Head evaluation, logistic solver, receipt validation and
planner's separate scoring are not included in the operator MAC estimate.

## 2. Incremental topological repair

RFC-06 invalidates a portal overlay whenever an observed arc changes.
RFC-07 maintains a current primitive-edge index, incident-key index and
per-region immutable pieces (local graph, portal set, local shortest-energy
macros). Bind to exactly one ledger object and scope. Never migrate receipts
across epochs. Primitive arc identity is (source, relation), including
parallel actions at identical endpoints.

Given newly appended receipts, compare the **current** status/destination
of affected keys with the indexed observed arcs:

- first observed arc: add that witnessed arc;
- conflict or removal from observed status: delete arc from current
  route graph; original journal and sticky conflict remain;
- agreeing observed receipt: retain original valid support IDs;
- new blocked receipt without observed arc: no route-graph change.

For a real topology change, mark old and new **endpoint regions** dirty.
This is necessary because adding/removing even one crossing arc can change
portal membership at both ends. Recompute only dirty regions' local
shortest-energy macro paths, sharing clean RegionPiece objects. Reassemble
a new RFC-06 PortalOverlay from primitives and region pieces. All macros
expand to current, witnessed primitive arcs with valid support IDs.
No macro becomes a new evidence entry, no teleportation. Positive costs.
A published snapshot is valid only for the exact ledger version.

**Exactness argument:** every observed path decomposes into maximal local
subpaths and inter-region arcs. Local all-portal shortest paths and the
start/goal connectors permit that decomposition with no larger cost.
Conversely all overlay routes expand into witnessed paths of identical
cost. Therefore minimum energy equals flat Dijkstra on the same observed
graph for sufficient query budgets. Unknown means no supported path in the
observed graph, not hidden unreachability. Depth- or other resource-constrained
minimum may need the already existing flat fallback.

Agreeing or no-arc receipts have a fast path: reuse all indexes and renew
revision lease without region Dijkstra/assembly. Structural repairs use
copy-on-write buckets and atomically publish after work/size checks.
If budget exhausted, previous snapshot remains stale and queries abstain,
or the confirmed-only controller falls back to flat search. Retry allowed
on the same ledger. Budgets cover Dijkstra expansions/scans, macro count,
primitive references, newly appended receipt count, dirty-region edge checks
and approximate copy/assembly item count. Publication-size limits are not
a strict heap limit; some bookkeeping happens before final size checks.
The ledger receipt tuple is materialized by RFC-05. Global index assembly
and copying remain linear in retained graph/macro records; this is **local
shortest-path recalculation**, not an O(delta)-only implementation.

AdaptiveConfirmedPlanner repairs before confirmed-only single-path queries
within a separate bounded lifetime maintenance budget; session search budgets
are unchanged. Agreeing feedback can reuse every macro. If repair fails or
budget expires, use base planner. It requests one primitive action and waits
for actual independent feedback. Unknown and multi-alternative queries
retain ordinary RFC-05 semantics.

## 3. Region neurogenesis without moving anchors

A partition is an index over immutable canonical coordinates, not new
physical neurons. Count active vertices from observed incident arcs. A
region with >32 nodes and >=16 active vertices becomes eligible for split.
Perform a deterministic **local farthest-first cover** with supplied radius
.65; initial representative is the first opaque ID, then repeatedly farthest
from its nearest representative. Publish only a complete cover within
geometry/region/macro/work caps. A tight region is not split just for count.
Radius comes from RFC-06 structured geometry, not hidden cluster IDs.
Region IDs remain stable except for newly born/merged groups.

Small adjacent low-activity groups can merge when combined <=12 nodes,
active vertices <16 and full pairwise diameter <=.35. Hysteresis size
thresholds avoid immediate split/merge churn, not a guarantee under all
streams. Merge/split reclassify only observed arcs incident to moved
members, dirtying affected old/new endpoint regions. Globally assemble
the new immutable overlay as above. Center IDs stored as representatives;
no claim that edited partition carries a new certified global cover radius.
Energy costs remain provided positive action costs from RFC-05 (not learned
biochemical energetics), and risk ranking remains RFC-06 nominal-first.

### Controlled experiment design

Five seeds (17,41,97,121,171), 24-state 24-dimensional nonabelian worlds.
Independent seed training uses 32 fit, 16 selection, 16 calibration worlds
per seed. Then 32 newly generated worlds per phase (640 cumulative):
structured original law, reversed field law (hidden sign reversal while
observed cue unchanged), random-null law, original law returns.
Phase only belongs to simulator/evaluator; no phase/epoch given to model
other than opaque fresh-world scope. Independent placement observations
attempt all 48 source/relation pairs, with bounded repeats for recovery.
Every training receipt issued after prediction ticket. Test navigation
episodes before receiving that world's independent placement labels, two
goals on every fourth world. All policies start with empty ledgers, same
goals and 48-attempt limit; evaluator samples initially reachable tasks.
No remote inspection. Frozen RFC-06 navigation retains per-world monitor.
Forecast comparison is fixed seed expert, common evolving prior for missing
scores; irreversible cross-world suspension is a separate synthetic
heuristic comparator, **not** the exact RFC-06 in-session monitor.
Periodic refit control differs only in whether stable experts trigger
compute; same frozen-before-observation receipt stream. Additional
on-policy-only negative control: first three seeds, same phases but fresh
worlds, one navigation task per world; only actual first distinct action
feedback per key is training data, no placement/recovery oracle. Sparse
label availability can cause abstention; don't infer general policy gains.

Topology: 3 seeds ×384 states, 32 dimensions, four independently learned
weighted nonabelian actions, 16 separated regions, opaque shuffled names.
Initially local edges and subset of gateway edges observed; 24 batches
per world (new gateways, conflicting local/boundary receipts, agreeing
repeats). Compare repair against full RFC-06 rebuild **only when its lease
invalidates**, and exact flat Dijkstra on the same current observed graph.
Eight queries after each batch, all primitive receipts validated. Also
start with one coarse region and adapt from activity; 32 matched queries
before/after subdivision, plus eight after a subsequent structural repair.
Actual recurrent controller follows confirmed actions after repair. Merge
path and exhausted budgets covered by unit tests. Contradictions represent
external conflicting observations, not proof either is true.

## 4. Results

Release audit, 640 sequential worlds, 91667 physically simulated independent
placement/recovery attempts, 320 paired navigation tasks. Seed-model training
required 45214 separate traversal attempts. Equal-weight world Brier over
all supported target labels, using the common prior for abstentions:

| Phase | Fixed seed | Recent prior | Plastic default | Periodic refit | Plastic last 8 |
|---|---:|---:|---:|---:|---:|
| Original | .111803 | .226047 | .111803 | .111803 | .110285 |
| Reversed | .438364 | .226403 | .207471 | .204738 | .141769 |
| Random-null | .313547 | .215037 | .219374 | .221301 | .211304 |
| Original returns | .112436 | .228653 | .121732 | .121702 | .112745 |

Reversed last-8 fixed .440300, recent prior .227095, periodic .133223;
all five selected new experts after 21–22 completed reversal-world updates
(first used on next world); seed restored by world 4–5 after return.
Null last-8 coverage exactly zero (40 worlds); over entire null phase
151/160 worlds abstained. No instant recovery or perfect drift detection.
Gated scheduler uses 38 refits / 29184 repeated sample rows vs periodic
75 / 57600 (49.3% fewer); slight late reversal Brier trade-off.
30720 shared feature computations / 9216000 estimated operator MACs
vs 82704 expert/pair evaluations (unshared would require 24811200 estimated
operator MACs). Fit operator feature cost 8755200 MACs, excludes fitting
solver and receipt checks. Defaults and local-cover grouping chosen after
exploratory engineering runs on this compatible family; no independent
hyperparameter optimization or generalization claim.

| Phase | Flat RFC-05 | Frozen RFC-06 | Plastic RFC-07 |
|---|---:|---:|---:|
| Original, 80 tasks | 39 | 51 | 51 |
| Reversed, 80 tasks | 48 | 20 | 52 |
| Null, 80 tasks | 60 | 61 | 60 |
| Original returns, 80 tasks | 42 | 51 | 52 |
| Total / 320 | 189 | 183 | 215 |

Blocked attempts 372/406/322 respectively. All traversal policies use same
per-task attempt cap, actual counts differ. No invalid known action requests
or repeated probes. Navigation results are separate from placement labels,
but the same current world's independent placement observations arrive
AFTER navigation. They do enter future learning. No claim of on-policy
recovery from this experiment alone.

**Sparse on-policy negative control (new 384 worlds, 96 per phase):**
only 15/384 worlds supplied >=24 combined target labels (1 original,
2 reversed, 12 null, 0 return). The active model survives
12/96 original and 0/96 in the other phases. Results:

| Phase | Flat | Frozen | Plastic |
|---|---:|---:|---:|
| Original | 57 | 64 | 58 |
| Reversed | 52 | 30 | 52 |
| Null | 75 | 73 | 75 |
| Original returns | 53 | 68 | 53 |

Thus strict support guard correctly falls back for missing evidence but
forfeits useful prediction, **does not demonstrate autonomous continual
relearning**, and may be too conservative. Pool prequential support across
sparse trajectories with explicit bias/support checks in a future RFC.

**Topological repair (three 384-state worlds):**

| Work / correctness | Full RFC-06 rebuild | RFC-07 local |
|---|---:|---:|
| 72 batches, full rebuilds when lease invalidates | 54 | — |
| Macro shortest-path expansions | 23821 | 2822 |
| Macro shortest-path arc scans | 43407 | 5142 |
| Matched queries vs flat | 576 | 576 |

Both macro work metrics -88.15%. Local repair scanned 180 appended receipts,
90 dirty-region rebuilds, 1062 reused region pieces across batches,
4653 dirty-region edge checks and 259732 approximate copy/assembly items.
These are different units and not directly additive. No wall-time claim.

Adaptive geometry discovered 16 regions from one in each of three worlds,
using local cover (18432 distance evaluations and 1486 Dijkstra expansions /
2707 arc scans). Same 96 weighted queries, before/after:

| Metric | Coarse | Adapted |
|---|---:|---:|
| Query expansions | 17811 | 5634 |
| Query arc scans | 36470 | 11938 |

All 96 exact costs/reachability match. Including macro build expansions,
7120 vs 17811 (-60.0%), excluding geometry/assembly. All 24 post-split
repair queries match flat; each later conflict dirtied one region and reused
15. Controller executed 26 actual primitive actions across three runs,
26 overlay queries, zero flat fallback; 23 agreeing receipt checks during
sessions. Merge exercised separately by unit tests. Earlier exploratory
binary subdivision overproduced portals and increased arc work; the local
cover was selected as the better engineering design for this family.
No guarantee on randomly distributed or adversarial graph geometry.

## 5. Limits and future work

World boundaries and canonical context field are supplied. Tournament
eligibility based on supported labels from one world may be biased by
on-policy sampling; insufficient evidence suspends rather than invents
labels. No guarantee of recovery for arbitrary mechanism shift. Separate
recovery labels remain conditional finite-policy outcomes. Protected
seed memory, limited expert bank and finite replay registry may saturate.
No cross-scope route replay. Portal groups currently one level above
primitives; adaptive grouping does not rewire native synapses. Global
snapshot assembly still required; precise latency/heap and native
neuromodulatory signals require a separate integration gate.
