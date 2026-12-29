# RFC-06 — Predictive Relational Affordance & Hierarchical Geometry

**Status:** isolated research prototype. Synthetic, explicitly labeled
relations, supplied canonical anchors, supplied context field and trusted
simulator receipts. No native sensor, training, speech quality, GPU speed,
causal or real-world execution claims. RFC-01–05 modules unchanged.

## 1. Predictive affordance

The geometry of a predicted endpoint is not evidence that an action is
available. Learn three separate binary estimates per provided action label:

- available: externally observed attempted traversal succeeded;
- nominal: externally observed outcome matched the RFC-04/RFC-05 geometric
  candidate (blocked is negative; if no candidate, target is unlabeled);
- return3: conditional on an initial actual traversal, the result of a fixed
  recovery experiment: repeat the same action at most three times, stop on
  observed return to the original source. Three attempts without return are
  a negative result for **this particular bounded policy**, not proof of
  irreversibility or global unreachability. Initial blockage has no recovery
  label. Every recovery action consumes a new observed event ID.

Affordance samples derive labels from receipts already admitted to the RFC-05
ledger. Recovery traces must be contiguous, actually traversed/blocked,
same relation, same scope, no duplicate events, no continuation past the
first return. Incomplete non-return traces are not negative labels. No
hidden downstream graph search is used as a training target. As in RFC-05,
external attestation is a trust contract rather than authentication proof.

For source x and supplied observed canonical field c, derive y1,y2,y3 by
applying the learned same-action operator repeatedly. Features are ten scalar
contractions: dot products of x,y1,y2,y3 with c; minimum predicted projection
over the next three states; squared/cross terms of first two projections;
x dot y1 and norm(c). These are imagined states, not future observations.
World/entity/goal IDs, availability labels and hidden adjacency are not
features. No lexical grounding or automatic field discovery.

Fit a small regularized logistic head per relation and target. Fit, model
selection and calibration worlds are disjoint, and all one-step/recovery
event IDs are globally disjoint across these partitions and from RFC-04
operator-fitting IDs. Standardize on fit only. Enable only if both held-out
selection and calibration Brier gains vs the fit prevalence prior are at
least 4%. Calibration uses fixed five probability bins with observed
frequency, support (at least 32 examples / four worlds by default), and
fixed 16-pseudocount shrinkage toward raw prediction. Features outside
padded fit support, disabled heads, and unsupported bins abstain. Empirical
Wilson-style row intervals are descriptive (clustered observations violate
iid); no coverage or safety guarantee. Test worlds never enter fitting,
selection, or calibration.

## 2. Risk-guided search and drift gate

RFC-05 Pareto/A* search adds bounded **soft** cost on unknown edges:
energy + lambda * number unknown + risk_weight * sum(-log(max(.05,p_nominal))
+ return_weight*(1-p_return3)). Availability can substitute when nominal
is unavailable; unsupported terms add zero. This additive preference is
not an estimate of joint path survival probability and does not assume
independent edges. Observed availability overrides the model; blocked and
conflicted receipts still exclude edges. No model prediction inserts a
receipt or removes an unobserved action. Recurrent feedback still uses
only external observations; optional sensor from RFC-05 is NOT used in
the traversal experiment. Cache model scores for the pinned context
(separate setup work: three operator applications per scored pair plus
scalar feature/head computation). Potential remains an optimistic
energy-only lower bound on the candidate graph, not unknown real topology.

Given the held-out comparison, choose **nominal-only cost as conservative
API default** (return_weight=0); retain full recovery-weighted variant as
explicit experiment (return_weight=2). This post-evaluation engineering
choice is not an independently validated hyperparameter optimum.

Prequential monitor binds a specific evidence ledger and frozen score
table before new observations. On distinct newly observed edges compare
Brier loss of the applicable nominal/availability head against its fit
prior. Exclude prior history and repeated edge observations. After >=16
supported unique edges, mean excess loss >.05 suspends the predictive
penalty; a new sticky conflict or monitored support budget also suspends.
No automatic resume/online retraining. Fall back to plain RFC-05.
Monitoring is a heuristic; hidden mechanism change can escape detection,
especially on-policy with sparse/biased feedback. It never uses an
unobserved outcome or assumes shift-free deployment.

## 3. Certified sparse geometry

Balanced ball tree over canonical anchors. Nodes have conservative padded
covering radius. Lower bound to all member points is
max(0, norm(query-center)-radius). Best-first branch-and-bound returns
nearest AND second-nearest point, with deterministic tie-break. Prune only
when lower bound exceeds the second distance with floating-point margin.
If work budget interrupts certificate, abstain; no approximate endpoint
promotion. Original RFC-05 distance and competing-gap gate unchanged.
Tree and queries are bounded by node, visit, distance and estimated MAC
budgets. Sparse catalog scope includes candidate mapping to prevent reuse
across different exhausted indexes.

Adaptive batch: evaluate a deterministic unlabeled pilot (12 evenly
spaced queries), reuse those exact results, compare per-query measured
distance count plus amortized build against dense N. If expensive (>=.95
N), choose dense exact vector scan for remaining queries where budget
permits; otherwise tree. Pilot/build overhead counted, no guaranteed
speedup in high intrinsic dimension. Numeric MAC estimate includes operator
applications and distance contractions, excludes all scalar/sorting
work and actual CPU/GPU runtime. Dense matrix is not materialized.

## 4. Two-level witnessed geometry

Discover geometric regions by deterministic farthest-first cover up to
radius/budget (no teacher cluster IDs; radius and max region count supplied).
In the CURRENT ledger's observed directed graph, all edge endpoints crossing
regions are portals. Build shortest-energy intra-region paths between
portals, plus the observed inter-region edges. Each macro stores its
ordered primitive edges and original receipt IDs; an evidence-composed
chain is not necessarily a single witnessed trajectory, nor a new
physical connection or a compiled RFC-05 execution engram.

Queries build directed local connectors from start and into goal, including
direct same-region candidate; exact shortest-energy search on the portal
overlay reconstructs all original primitive edge receipts. This covers
any route decomposition in the observed graph, including routes that leave
and re-enter regions. Positive action costs. With unrestricted budgets,
optimal energy equals flat Dijkstra on the SAME observed graph. If shortest
energy violates depth/energy/work budget, abstain (adapter may fall back
within remaining compute budget to constrained RFC-05 search).

Pin overlay to ledger object/scope and initial structural signature.
New agreeing receipts preserve original support: incrementally check only
appended receipts for changes in edge status/destination. A new edge,
contradiction, scope/ledger replacement or structural change invalidates;
no in-place repair. Original receipt IDs remain in append-only ledger.
Validation scans reported separately; receipt tuple materialization and
index assembly are not wall-clock measurements.

RFC-05-compatible hierarchical confirmed-only planner adapter handles
single-hypothesis confirmed paths; unknown/multi-hypothesis/stale overlay
queries fall back to base planner. It always expands macros before action
requests (one action at a time and actual feedback, never teleporting).
Observed-only overlay cannot infer absent edges. Cache requires retaining
primitive graph and macro references: arc count is not actual heap/RSS cost.

## 5. Experiments

Five seeds (17,41,97,121,171), 24-state 24-dimensional nonabelian rotation
worlds. Operators from independent 600/260 one-step RFC-04 training/cal.
Per seed 32 fit, 16 selection, 16 calibration and 20 new test worlds for
structured field; same partition counts for random-null family, and 20
random held-out shift worlds. Structured teacher: source field projection
below -.29 blocks both outgoing relations (sink); other edges have
stochastic blockage and redirects shared by context field, with fixed
world realization. Context field is observed/supplied, teacher thresholds
not supplied. Random-null edges are independent of geometry/cues.
Training simulator explicitly places the agent at each candidate source
and observes attempted action and up to three recovery attempts; test
planning cannot reset into arbitrary states. Test label/evaluation receipts
are separate from all feedback ledgers. Initial-reachability-conditioned
tasks from hidden graph evaluator only; no true route exposed. Three newly
sampled reachable goals per test world (distance >=3), 300 tasks. Identical
48 traversal-attempt limits/no remote inspection. Baseline RFC-05; nominal
soft penalty; nominal + optional return3 soft penalty.

### Predictive quality

All 30 structured heads enabled; 0/30 random-null heads enabled. Three
targets estimated on independent held-out worlds; unsupported estimates
use their fit prior for aggregate Brier (not omitted from denominator).

| Target | N | Supported | Prior Brier | RFC-06 Brier |
|---|---:|---:|---:|---:|
| Availability | 4800 | 4147 | .226763 | .091929 |
| Nominal outcome | 4800 | 4357 | .237475 | .110039 |
| Bounded return3 | 3132 | 2298 | .204338 | .149388 |

22606 fit, 11421 selection, 11375 calibration traversal attempts
(45402 structured observations including recovery and blocked attempts;
additional random-control data not counted here). No native training
throughput claim.

Under structured-to-random mechanism shift with overlapping geometric cues,
Brier errors increase to .331596/.347298/.220591 vs corresponding structured
fit-prior scores .213973/.234978/.187005. Thus feature support alone
does NOT detect hidden mechanism changes. Independent monitoring stress:
uniform random order of the 48 observed edge attempts per world,
separate evaluation ledgers. 0/100 structured suspensions, 99/100 shifted
worlds suspended (mean 19.79 total observed attempts at detection among
detected worlds). One shifted world escapes; this is not on-policy
detection accuracy or a formal guarantee.

| Traversal-only policy | Goals/300 | Attempts | Blocked | Redirected vs geometry | Goal unreachable at stop |
|---|---:|---:|---:|---:|---:|
| RFC-05 | 173 | 1256 | 300 | 57 | 127 |
| Nominal soft cost | 227 | 1372 | 195 | 53 | 73 |
| Nominal + return3 | 225 | 1373 | 194 | 45 | 75 |

Both learned variants improve success over RFC-05 in this compatible
family. Return3 additive cost did NOT improve over nominal-only; preserve
as optional research. Higher success requires more total attempts and
search expansions. None of the policies guarantees viability; external
inspection remains necessary for confirmed availability before commitment.
Zero known blocked/conflicted requests or repeated probes of known edges.

### Structured hierarchy and exact index

Three 384-state, 32-dimensional worlds: 16 geometrically separated
regions of 24 local nonabelian states, four independently learned actions
(1200/400 one-step pairs per relation). Inter-region C/D links only at
two gateway locations per region; directed actions weighted. Opaque IDs
shuffled. External simulator records all action availability/traversal
attempts; overlay gets ONLY these receipts. Region cover radius .65, cap
32 (discovers 16 per world), 32 portals per world. 96 held-out weighted
confirmed-path queries (32 per world), mixture of intra/inter-region
queries, exact energy and receipt-expanded paths agree with flat Dijkstra.
6 actual confirmed-only recurrent episodes use the adapter (39 primitive
action requests, zero unknown probes or fallback queries); agreeing
receipts retain overlay; new conflicting receipts reject it.

| Metric across three worlds | Flat/dense | RFC-06 |
|---|---:|---:|
| Endpoint pair/center distance evaluations incl tree build | 1769472 | 885416 |
| Estimated coordinate MACs | 59342976 | 31053184 |
| Search expansions incl local connectors | 15395 | 5082 |
| Search arc scans incl local connectors | 32184 | 9756 |
| Primitive vs overlay arcs (not total storage) | 2400 | 192 |

All 4608 sparse gate outputs match dense RFC-05 outputs, including any
abstentions; independent nearest-two certificates also tested directly.
Region cover cost 18432 distances; hierarchy precompute 1104 expansions/
2016 arc scans, 384 retained primitive references in overlay macros,
42 incremental receipt validation scans (including conflicts). Roughly
50% fewer distance evaluations and 67% fewer query expansions in this
structured family; not wall time. Full underlying observed graph retained.
No arbitrary-graph efficiency claim.

Uniform random 512-point 64D control, 32 queries: exact tree 20448 query
distance evaluations vs direct 16384, i.e. slower by this work metric.
Adaptive selects dense fallback after pilot; 17908 query evaluations and
3584 tree-build evaluations (21492 total). Thus fallback limits subsequent
tree overhead but does not erase pilot/build cost. All 32 nearest-two
results exact. Additional incomplete-graph control checks reachability
against flat observed-only graph, not hidden truth: 3 worlds with 24
nodes each and incomplete receipts, 96 queries total, 3 matched witnessed
paths and 93 matching no-observed-path results. Overlay query expansions
362 versus 173 flat; incomplete low-portal-reuse graphs can cost more.
No new edges were synthesized.

Both predictive traversal variants score 14400 source/action pairs each
(4320000 estimated operator MACs, plus scalar work); none of the 300
structured episodes triggers the drift monitor. The separate random-order
shift stress is not a test of drift adaptation under actual policy feedback.

## Limits / next gates

No unknown-role/action discovery, context-field discovery, arbitrary
nonstationary environment or learned goals. The model family is explicitly
compatible with the synthetic context field; transfer to unmodeled shifts
is not established. Prediction affects ranking only, never evidence or
permission. Portal macros currently one level above primitives, not an
unbounded recursive hierarchy; maintain adaptive multi-level repair,
sparse/compact native index and context-switch semantics as future gates.
Measure paired native evidence, real sensor costs, latency/memory, speech
and learning quality before promotion. Main and native runtime untouched.
