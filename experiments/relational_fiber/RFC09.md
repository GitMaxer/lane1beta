# RFC-09 — Return-Constrained Epistemic Navigation & Evidence-Balanced Context Memory

**Status:** isolated research prototype building on RFC-01–08. Native mesh,
Genesis, main, metabolic state, trainer and speech unchanged. This is a
synthetic directed action graph with known immutable canonical anchors,
supplied relation labels, cue, and opaque world boundaries. Only externally
observed physical traversal is eligible to train continual experts. No remote
sensor, source placement during evaluation, hidden map, regime label, or
guaranteed safety.

## 1. Hypothesis and negative RFC-08 result

RFC-08 adaptive exploration reached 672/960 goals, but 312 of these goals
became unreachable from the final exploratory state. Its post-goal acquisition
ranked information by soft escape hints instead of requiring a return plan.
RFC-09 treats the last observed goal as an anchor, and ranks *tours*, not
outbound frontiers in isolation. Compare witnessed and predictive return
constraints against both unconstrained adaptive and passive controls. A lower
stranding count can reflect abstention, not better navigation; always report
how many episodes explored, additional distinct labels, actual returns
among explored episodes, and energy. Goal arrival is latched separately from
end-of-episode goal position and hidden-map reachability.

## 2. Bounded directed reverse return atlas

At each fresh route query build reverse adjacency from pinned catalog and
the actual scoped ledger. Observed nonconflicted edges carry their evidence
IDs. Missing edges are excluded in witnessed mode. Predictive mode can
include a geometric target only if its nominal probability is supported by
a pre-issued expert and >= .45. Blocked/conflicted edges never participate.
No inferred inverse of an operator (the algebraic inverse is not an observed
available relation).

Reverse search from the goal stores Pareto labels over step count, energy,
unknown-action count, residual-integration MACs, and risk. Only labels
dominating in every dimension can discard another. Each candidate path
has exact ordered edges. Strictly positive energy prevents beneficial cycles.
Per-query expansion/generated/arcs scan and integration bounds are inherited
from SearchBudget; partial search can miss a feasible return, not prove it
impossible. The atlas is immutable and pinned to the exact ledger object,
scope and version. Stale/foreign queries fail closed. Unit comparison
checks confirmed atlas vs independent confirmed_dijkstra for all anchors in
a partially observed directed world.

For observed edges risk=0 **conditional on the static evidence remaining
valid**. Unknown edge risk = 1 - supported nominal probability. Return path
risk is the sum of those values, not an independence/product calculation.
Because head estimates are not population-calibrated over these selective
trajectories, the sum is a heuristic, not a valid probability bound.
Rank feasible paths first by risk then energy, depth and other resources.
No graph label is created by search or by an algebraic prediction.

Separate static weighted-topology work check (RFC07 topology fixtures,
seeds 103 and 197, 384 anchors each, 96 queries each to one goal per
graph): all 192 shortest observed paths matched confirmed_dijkstra
in energy and supporting evidence. One reverse atlas per graph required
409 + 384 = 793 expansions versus 17,631 + 20,544 = 38,175 expansions
for separate Dijkstra queries (48.1x fewer expansions). Atlas additionally
scanned 3,072 proposal keys and generated 1,720 labels/arc checks.
Direct query scans 83,520; direct adjacency rebuilding and atlas
dominance/query-label operations not counted. This isolated static fixture
uses external placed observations, not continual training; no latency,
native or GPU claim. Script and raw results in release evidence.

## 3. Reserve both possible branches

At the actual goal anchor, enumerate confirmed prefixes with Pareto
depth/energy/integration labels; choose one genuinely unobserved action
with a nominal destination. For a blocked outcome (stay at source) and the
nominal successful outcome (at target), require independently feasible
return paths. Exclude the tested action from blocked-return path, even if
the reverse atlas imagined it; conservative omission of alternate paths
is possible. Both branches use the same remaining quota, actual per-action
energy costs, receipt capacity, unknown and integration budgets. A tour may
not be issued if either branch cannot reserve.

For each resource:
    reserve = confirmed_prefix + probe + max(blocked_return, nominal_return)

Risk proxy:
    redirect = clamp(max(0, p_available - p_nominal) + .08, 0, 1)
    if a head abstains, use pessimistic heuristic .30
    risk = redirect + max(blocked_return_risk, nominal_return_risk) <= .95

Separate heads need not yield coherent probabilities. Neither .08 margin nor
.30 fallback is a confidence interval. They are experimental constants, not
estimated worst-case physical risk. Unknown return routes require supported
nominal predictions; if outward nominal abstains, only witnessed returns
are allowed. A witnessed tour is still conditional on intended/blocked
outcome; an unexpected redirect can leave the witnessed basin.
A genuinely robust all-destination return guarantee is unavailable with
arbitrary unknown redirects and no sensor. Do not equate tour constraint
with safe exploration.

Use RFC-08 leverage/cell novelty and ensemble disagreement/entropy, but
rank information per worst-branch reservation and risk:
    information = .60 normalized_leverage / sqrt(1+cell_count)
                + .85 disagreement / ln(2) + .25 entropy / ln(2)
    score = information / ((1+risk) * (reserve_energy+.25))
This experiment uses deterministic ranking, not the RFC-08 epsilon random
policy. The directed frontier scan counts candidate evaluations and
coverage checks independently. Reverse search consumes part of existing
planning work budgets; all cost/macs estimates are synthetic counters,
not wall-clock or GPU throughput.

## 4. Actual cyclic acquisition controller

ReturnConstrainedSession inherits the mission and receipt handshake.
Latch actual mission arrival at the goal; no teleportation. Start new
tours only from that actual goal. Execute confirmed prefix one request at
a time, re-check remaining reservation, then one unknown outward probe.
Recheck actual observed return path, follow only the matching branch.
Every later unknown return action is a probe, not an observed edge.
Unexpected redirects or invalidated return path trigger bounded replanning
from the actual state. If atlas has no viable return, inherited mission
planner tries emergency recovery within the same remaining optional quota;
no new epistemic tour until actual return. Conflict stops execution.
Known transit and blocked actions cost energy. If the last action exhausts
the quota but returns, count it only upon actual feedback. No success
assumed for an exhausted/off-anchor organism.

No in-world dynamic topology guarantee: contradiction invalidates evidence
and stops the session. A reserve covers the planned sequence of operations,
not a provably successful future traversal. Recovery may consume additional
actions within the reserved overall budget, or fail. The witnessed policy
allows only known return paths in planning but emergency recovery can try
unknown paths if an actual redirect defeats the reserve.

## 5. Evidence-balanced context memory

Each resident expert still has a pre-issued frozen ticket; one primary
binary label per distinct uncontested traversal (nominal if snap exists,
availability otherwise). No inspections or inferred labels. Same global
receipt/world/operator replay rejection as RFC08. All candidates start
with empty future-evidence tournament, and holdout groups remain disjoint
and chronological. No within-fit leakage from candidate evaluation history.

Instead of world-only means, group actual observations into
(relation, coarse cue-projection cell) strata. Each qualifying cell needs
>=3 rows across >=2 distinct world batches. Inside the cell, average each
world's mean excess Brier against its own pre-issued dynamic prior. Average
these cell means with equal weight. Overall gate requires >=24 labels,
>=4 distinct worlds, >=3 supported cells, >=2 source cue cells and both
relation labels (or all relations when only one), both classes with >=2
observations. Mean excess <= -.018, average coverage >=.30, >=60% of
supported cells show positive gain and worst mean cell excess <=.12.
Require two consecutive qualifying windows with fresh nonempty evidence
for activation. Empty worlds age the window and reset confirmation streak.
The original seed may initially be active from pretraining as in RFC08.
Short 4-world fast guard uses >=3 worlds / >=12 rows / >=2 cells and
paired excess >.035 to suspend and clear current expert's fresh history.
No permanent deletion of the protected seed.

Fit-only balancing: group actual rows by relation/cell, cap each large
stratum to max(8, ceil(2*median nonempty stratum count)), select existing
receipts round-robin within each stratum by world. Respect overall fit cap.
Hold selection/calibration rows untouched; same sparse logistic, separate
fit/select/cal partitions, calibrated abstention and future promotion.
This reduces overrepresentation but cannot correct missing/unreachable
data, unknown sampling propensity, or distributional shift.

A bounded context engram per resident expert maintains observed mean
primary outcomes per cell, exponential update .85 old + .15 fresh,
saturating count up to 255. Only a pre-issued expert retained and freshly
qualified at end of a new world can update its engram; not the world of
birth or initial allocation. A candidate within .006 paired loss of the
best may use fingerprint distance over >=3 common cells with >=2 historical
updates as a tie-breaker, **only after both have been freshly qualified**.
No hidden true context IDs or persistent cross-world edge receipts.
Expert identity is a latent model hypothesis, not a discovered ground-truth
regime. Context memory is discarded with expert eviction (max four experts,
seed protected). Track context births, recalls, switches, fit balancing
drops and fingerprint tie changes. Activation/recall depends on current
evidence, not a direct signature lookup.

Optional local post-mission context arbitration is a separate ablation.
It uses only actual distinct nonconflicted mission traversals observed
before acquisition, not hidden graph or later return outcomes. Require >=6
rows, >=3 relation/cue cells, >=2 relations, both outcomes with >=2 rows.
Compare every resident expert's frozen predictions against the same
pre-issued prior, balanced over cells; require mean excess <=-.02,
coverage >=.60 and >=60% cells improving. If none qualifies, abstain.
Retain eligible global expert within .04 of best. Insufficient local data
preserves global choice. The alternate, if any, is only a temporary route
hypothesis; **does not modify the global ticket, learner or full-graph
prequential score**, does not add fitting rows beyond actual receipts.
Use the local route expert for nominal return probability and outbound
hazard; inherited mission and emergency planner remains global. No second
operator/feature computation. One evaluation per completed mission.
A strong local result is not global activation, and biased local support
can still select the wrong hypothesis.

## 6. Evaluation protocol

Exploratory seeds 251 and 277. Release fixed disjoint seeds
307,359,401,443; 48 new 24-state worlds per phase, five phases:
original, reversed cue law, random null, original return, reversed return.
Hidden regimes enter only simulator/evaluator. Seed training 32/16/16
worlds from original law with independently placed observations, separately
counted. No source placement, inspection or hidden transition outcomes in
continual episodes: one actual initial observation and one ledger. Same
initially reachable tasks sampled by independent evaluator, same paired
noise and total attempt/energy budget 24; optional extra quota max12,
adaptively reduced to 3 by each learner using prior evidence. Mission
arrival latched separately; all optional actions paid from remaining cap.

Eight policies:
- RFC08 passive and adaptive unconstrained.
- RFC08 learner + witnessed and predictive round-trip policies.
- Balanced memory + passive and unconstrained adaptive.
- Balanced memory + predictive return; same + local context ablation.

Report late common-prior Brier on all 48 primary outcomes per world before
task (last eight worlds/phase/seed), deployment-prior Brier and coverage.
Simulator hidden graph used only to sample reachable task, execute actual
requested transition and independently score full graph / end reachability.
Track goal arrivals, actual final at goal, explored-and-returned count,
stranding, tours, redirect/recovery probes, additional distinct labels and
resource use. Never conflate abstaining with safe exploration or claim
significance from several seeds.

## 7. Release results

Four disjoint release seeds, 960 paired task worlds, 7,680 policy episodes.
All broad release gates fixed after exploratory seed 251 passed. Gates
compare observed stranding/return rate among actually explored episodes,
predictive extra distinct labels vs witnessed, and candidate birth. They
are not proof of safety or universal memory superiority.

| Policy | Goal arrivals /960 | Energy | Explored | Returned among explored | Unreachable after goal | Extra distinct |
|---|---:|---:|---:|---:|---:|---:|
| RFC08 passive | 670 | 4570 | 0 | — | 0 | 0 |
| RFC08 adaptive | 688 | 7420 | 688 | 198 | 312 | 2643 |
| Witnessed | 662 | 5042 | 112 | 112 | 0 | 119 |
| Predictive | 665 | 5607 | 174 | 147 | 27 | 515 |
| Balanced passive | 646 | 4529 | 0 | — | 0 | 0 |
| Balanced adaptive | 675 | 7469 | 675 | 196 | 316 | 2715 |
| Balanced return | 651 | 5900 | 233 | 195 | 38 | 677 |
| Balanced local return | 658 | 5904 | 235 | 191 | 43 | 693 |

Actual return among explored: 28.78% RFC08 adaptive, 100% witnessed,
84.48% predictive, 29.04% balanced adaptive, 83.69% balanced return,
81.28% balanced local return. Predictive spends 24.43% less total energy
than RFC08 adaptive, but consumes 1039 vs 2801 extra actions and acquires
515 vs 2643 extra distinct observations. Not a fixed-acquisition-volume
comparison. Witnessed made 118 tours and all returned, but there were 5
redirects and emergency recovery occurred; zero observed failures is NOT
a worst-case guarantee. Predictive 221/248 tours returned; balanced return
285/323 and local return 281/325. Local return had 44 final off-goal
exploring episodes, 43 of which lacked any evaluator-known return route.

Descriptive matched subset, no selection unbiasedness claim: across 174
worlds where RFC08 adaptive and predictive both explored, actual return
33 vs 147, unreachable 80 vs 27, extra actions 821 vs 1039.
On 19 of these with equal count of extra attempts (72 each), returns
9 vs 15, unreachable 8 vs 4. Balanced adaptive vs balanced return:
230 co-explored worlds, returns 54 vs 193, unreachable 110 vs 37.
Only 27 co-explored worlds had equal extra actions, returns 10 vs 20,
unreachable 15 vs 7. These are posthoc descriptive subsets; learning
histories, task success and trajectory selection may differ.

Late common-prior Brier (last 8 worlds per phase/seed; lower is better):

| Policy | Original | Reversed | Null | Original return | Reversed return |
|---|---:|---:|---:|---:|---:|
| RFC08 passive | .12261 | .20098 | .23234 | .11922 | .15725 |
| RFC08 adaptive | .11012 | .18953 | .23234 | .10491 | .15535 |
| Witnessed | .11012 | .19456 | .23234 | .12182 | .16910 |
| Predictive | .11012 | .20258 | .23234 | .11117 | .15584 |
| Balanced passive | .15482 | .21693 | .23508 | .13206 | .18095 |
| Balanced adaptive | .11714 | .18020 | .23234 | .10411 | .15709 |
| Balanced return | .14408 | .21289 | .23234 | .13077 | .14220 |
| Balanced local return | .14408 | .21289 | .23234 | .12404 | .14079 |

Balanced unconstrained learning improves first-reversal late Brier
by 4.92%, but worsens original phase and second reversal vs RFC08.
Null active worlds: 9/192 vs 16/192 for unconstrained balanced vs RFC08,
late coverage zero for both. Balanced passive null late coverage .0775
and late Brier .23508 (worse than common prior); balancing alone is
not sufficient for avoiding false activation. Balanced return and
local return have better second-reversal late Brier but fewer first
reversal candidate activations and goal arrivals than RFC08, and slower
first adaptation. The local route gate chose alternate 13 times and
abstained 43 times; it did not beat balanced return on return rate.
No evidence to promote it as default.

Context events across 960 worlds: balanced adaptive 15 candidate
births, 13 recalls of historically updated experts, 23 switches,
6 fingerprint tie changes; balanced return 23 births, 22 recalls,
25 switches, 0 fingerprint tie changes. These are model hypothesis IDs,
not true regime segmentation. In repeated reversal the ordinary balanced
return reused a previous first-reversal expert in 3/4 seeds (first at
worlds 5,8,14), local mode in 2/4 (4,8); some late gains reflect new
fits, not merely recall. Retention and novelty constraints remain open.

All modes compute 46,080 feature rows/13,824,000 operator MAC estimates
per stream. Predictive vs RFC08 adaptive: expansions 36,155 vs 29,810;
potential scans 158,356 vs 111,500; integration MACs 10,401,952 vs
10,591,612. Thus additional return graph search costs work even while
action energy is lower. The separate shared-atlas benchmark does not
imply whole-pipeline speedup.

Release audit was started before adding single-relation-bank handling
(min_actions=min(2,bank relation count), unchanged for tested dual-relation
worlds), test-only exact atlas comparison and pure release validation
function. Final code ran all 232 unit tests; validate_release explicitly
passed on archived release records. All preceding experimental source
files are unchanged except workflow/README, and RFC01–07 regression
outputs match prior evidence byte-for-byte. CI reruns all nine audits.

## 8. Limits and integration gates

Context and risk parameters are experimental choices. Observational
imbalance, missing support, correlated strata, weak novel model fitting and
early false null activation remain possible. The stronger return constraint
can sharply reduce the quantity of experience and delay adaptation.
No theorem of safe exploration in the arbitrary redirected graph.
No hidden state/true regime discovery, native speech/perplexity,
actual metabolic measurements, GPU throughput, RSS or native training
improvement demonstrated. Preserve main and native mechanisms; only
promote after paired native evidence and explicit review.
