# RFC-08 — Active Epistemic Geometry & Autonomous Experience Acquisition

**Status:** isolated research prototype building on RFC-01–07. Fixed
canonical anchors, labeled relations, supplied context field and opaque world
boundary; trusted simulator traversal feedback. No native wiring, language,
physical metabolic or GPU speed claim. Main / previous modules untouched.

## 1. Sparse paired evidence instead of per-world minimum

RFC-07's sparse on-policy control found that 15/384 worlds supplied >=24
combined target labels; its per-world gate usually disabled useful models
and did not recover. RFC-08 pools distinct action observations across new
worlds while retaining chronological independence.

One ticket freezes every resident expert score and recent prevalence before
any traversal. It binds the actual ledger and catalog plus provided cue.
At finish take only the first actual traversal of each nonconflicted
source/action key in the pinned ledger. Independent inspections do not
train this version. All used event IDs (even unused state observations and
conflicts) and world IDs are spent in a bounded replay registry. No reuse
of a world, no admission of an operator-fitting event, no hidden labels.
Empty batches still age the window. A stale/foreign ledger or replay
fails closed. Receipts attest external input; IDs are not authentication.

Primary tournament target is **one label per distinct observed action**:
nominal endpoint success if there is a geometric candidate; otherwise
actual availability. Availability/nominal are not counted as two independent
support observations. For expert p and frozen smoothed prior b:

    D(e,w) = mean over observed keys [(p-y)^2 - (b-y)^2]

Unsupported estimates use b in both loss and planning abstention; in
planning the prior is NOT a risk permission. Each nonempty world gets
equal weight, no iid significance claim. Recent prior uses Laplace
smoothing over last 12 completed world batches (retains previous prior
for a target with no recent labels). Both predicted and
unsupported keys are counted in paired loss.

Default tournament: sliding last 12 worlds, >=24 distinct primary
labels across >=4 worlds, >=2 of three source cue-projection cells,
>=2 relations (or all if fewer), both classes with >=2 rows, mean coverage
>=.30, mean excess loss <=-.018. Hysteresis .018 when switching between
eligible experts. Fast excess loss guard on last four worlds (>=3
nonempty, >=12 rows, both classes/relations/cells) suspends if >.035
and clears that expert's scores. Increment latent drift counter; this
is a detected discrepancy, not an inferred true hidden regime ID.
A full unsupported/ineligible window also suspends. Future observations
can reconfirm an old expert; no permanent deletion of seed.

## 2. Novel experts from sparse experience

New candidate fits when risk suspended, at most every 8 revisions,
once rolling 32 world groups available. Split chronologically 16 fit,
8 model selection, 8 calibration; no overlapping worlds/events within
a fit. All groups are actual policy feedback, not independent source
placement. Earlier candidates' training data may be in later training
windows, but no candidate is evaluated in its own birth world.

Fit separate two binary heads (availability and nominal), but share
geometric coefficients across supplied relation labels and include
relation offsets. Use six fixed RFC-06 contractions (source, one/two/three
imagined same-action cue projections, square and product), standardize
on fit only and add one-hot relation offsets. World-balanced regularized
logistic solver (ridge .06) and chronological grouped holdouts.
Minimum fit/select/cal labels 48/20/20, >=4 distinct worlds in each,
both fit classes >=4. Raw probability must improve over training prior in
both holdouts by >=2.5% Brier. Fixed 5 calibration bins; require >=4 rows
and >=2 worlds in predicted bin; shrink bin frequency toward raw probability
with 8 pseudo-counts, abstain outside padded fit feature box.
This is engineering calibration on biased sampled trajectories, not a
guarantee over unvisited keys. Return3 deliberately abstains because the
policy does not run separate full recovery trials.

Bounded memory: up to four experts, seed protected, least recently used
non-active non-seed expert evicted. New candidate starts with zero future
tournament observations; only promoted after future actual receipts.
Use existing AffordancePlanner risk cost and in-session monitor.
Preserve existing ledger conflicts and no promotion of predictions to facts.
Replay uses existing sample objects. If fit cap tight, stratify ONLY fit
rows by world/relation/cue cell and cycle deterministic strata; select/cal
unchanged. This is coverage-oriented bounded replay, not resampling
synthetic outcomes. Default audit usually does not hit the replay cap;
unit test checks thinning explicitly.

## 3. Epistemic geometry and energy-ranked frontier

For relation r use recent physical samples' four projection features
with intercept:

    f = [1, source dot cue, T(source) dot cue,
         T^2(source) dot cue, T^3(source) dot cue]
    G_r = 2 I + sum f_i f_i^T
    novelty = log(1 + f^T inverse(G_r) f)

This regularized 5-dimensional information geometry is a leverage
heuristic, not posterior mutual information or guaranteed reduction
in uncertainty. Compute once per world from bounded recent experience,
inverse once per relation. Features for each candidate pair computed
once and shared by every resident expert; report estimated learned
operator MACs separately (three applications per pair). Head evaluation, Gram matrix update/inversion, fitting and frontier
search are not included in this operator MAC count. TicketRiskPlanner
reuses the frozen score table for mission planning rather than evaluating
learned geometric features and probabilities a second time. Exact table
and route equivalence are covered by unit tests.

Use calibrated supported nominal-probability disagreement
H(mean p) - mean H(p) (nonnegative numerical clamp), zero for <2 experts.
Use binary entropy of mean probability, or current prior if unsupported.
Cell novelty decays by the count of distinct already attempted keys
in the same relation and coarse projection cell this world. Normalize
leverage by maximum across proposed pairs.

For a frontier (reachable via confirmed prefix then one unknown action):

    information = .60 normalized_leverage / sqrt(1+cell_count)
                + .85 disagreement / ln(2) + .25 entropy / ln(2)
    score = information * (.35 + .65 escape) / (prefix_energy + action_cost)

Escape is maximum supported available probability at the imagined endpoint,
using recent prior for unsupported heads, .5 if no active expert/snap.
It is a soft heuristic, NOT observed viability, returnability, or safe
transition. No unobserved endpoint or edge is inserted into the ledger.
10% random exploration uses inverse-cost sampling from the actual
enumerated frontier set; record selection probability, not population
propensity. Deterministic novelty-only ablation uses only normalized
leverage/cell discount and same soft escape/cost. Uniform comparator
samples inverse-cost without info/escape. Compare these separately;
not an unbiased estimate of unvisited action labels, no importance
weighting of unreachable data.

Frontier search traverses only observed, nonconflicted prefixes and
enumerates first unknown actions. Pareto depth/energy labels; bounds
expansions, generated arcs including scan, attempts, energy, one-unknown
limit, total integration MACs. Missing geometric snap permits observation
request with expected destination None. Partial frontier search can
rank candidates found under bounds; not globally optimal information.
All scored candidate keys and coverage scans counted separately.
A chosen prefix is followed as long as it remains observed and within
budget, avoiding oscillation from resampling each transit step.

## 4. Autonomous acquisition via recurrent feedback

ExperienceSession extends RFC-05 one-request/one-feedback state machine.
Single actual initial state for mission and acquisition, single ledger
and total budgets. Mission uses normal risk planner; once actual goal
arrival witnessed, latch mission success. Only then may optional
acquisition continue from that exact state. No re-placement/reset,
remote sensor or use of hidden graph beyond simulator after actual
request. Unknown/blocked/redirected observations all spend attempts and
action energy; repeated known transit also charged. No repeated probes
of known blocked/conflicted/observed action. Conflict stops session.
Every explorer request charges measured-state operator residual work
as in RFC-05. End state may no longer be the goal; report loss of
reachability back to goal (evaluator only). Not a safe exploration
guarantee. If preserving physical goal position matters, disable this
optional phase.

Total attempt/energy cap 24; optional acquisition max 12 within remaining
budget; no requirement to spend all. Passive pooled variant spends zero
extra. Adaptive resource scheduling uses only pre-issued past feedback:
last six scores, >=4 nonempty / >=24 labels / >=2 cells, mean paired gain
>=.03 and coverage >=.60 => 3 extra attempts instead of 12. Otherwise
full optional quota. No extra quota after unsuccessful mission; this
makes reachability a possible selection bias and a known limitation.

## 5. Experimental protocol

Exploratory pilot seeds 17 and 41 used to confirm basic design. Release
uses disjoint seeds 97,121,171,211,239, 48 new 24-state worlds per phase:
original structured, hidden cue-sign reversal, random-null, original
returns. No phase label enters learner. Same independent seed training
32/16/16 worlds per seed (placement-based pretraining counted, not
continual acquisition). Each evaluation goal initially reachable by
external hidden graph evaluator, same paired starts/goals/budget and
measurement seed; all actual transition labels during continual stream
from requested physical actions. No recovery label acquisition.

Seven policies: frozen RFC-06, sparse RFC-07, pooled RFC-08 passive,
inverse-cost random frontier, geometric novelty-only ablation,
epistemic frontier, adaptive optional quota. All mission success counted
at witnessed arrival, not final end location after exploratory action.
All budgets identical caps; actual consumed energy differs. Use actual
per-action energy costs (all 1 in these synthetic worlds).

Full-graph Brier **external evaluator only** on the pre-issued snapshot
before task and observations: all 48 primary nominal outcomes per world,
including unreachable or unchosen actions. Missing predictions use the
same seed fit prior for every policy (common comparison). Also record
deployment-prevalence fallback Brier, coverage, actual distinct labels,
extra energy/blocked probes, search work, post-goal return reachability.
Hidden map also samples initially reachable goals and simulates outcomes
only after requests; never a model/training input. Report Brier per world
and last eight worlds per phase/seed; no statistical significance claim.
No assumption that successful in-distribution learning implies knowledge
on arbitrary unvisited states. Separate null phase can reveal false
model promotion under biased experience.

## 6. Release results

Five disjoint release seeds, 960 paired task worlds, 6,720 policy episodes.
Late common-prior Brier (last 8 worlds per phase per seed; lower is better):

| Policy | Original | Reversed | Null | Original return |
|---|---:|---:|---:|---:|
| Frozen RFC-06 | .11129 | .48404 | .34254 | .11028 |
| Sparse RFC-07 | .23607 | .23770 | .23061 | .23602 |
| Pooled passive | .11129 | .19168 | .23164 | .11028 |
| Uniform frontier | .11129 | .17140 | .23061 | .11028 |
| Novelty-only | .11129 | .16954 | .23061 | .11028 |
| Epistemic | .11129 | .16799 | .23061 | .11028 |
| Adaptive | .11129 | .15696 | .23061 | .11028 |

Adaptive deployment-prior late Brier: .11788 / .16035 / .23308 / .11513.
Late supported coverage: .9031 / .9568 / .0000 / .9161.
All five adaptive seeds first use a non-seed expert at reversal world 32
(1-indexed); each has lower late Brier than its passive counterpart.
The modest mean epistemic-vs-uniform gain (.00341) is not uniform across
seeds; novelty-only has comparable performance. The large improvement over
RFC-07 includes evidence pooling, not just directed acquisition.

| Policy | Goal arrivals /960 | Energy | Extra attempts | Extra distinct | Goal unreachable after acquisition |
|---|---:|---:|---:|---:|---:|
| Frozen | 622 | 4983 | — | — | — |
| RFC-07 | 588 | 4750 | — | — | — |
| Passive | 667 | 4901 | 0 | 0 | 0 |
| Uniform | 671 | 8655 | 3768 | 3316 | 395 |
| Novelty | 676 | 8750 | 3817 | 3597 | 399 |
| Epistemic | 673 | 8829 | 3872 | 3577 | 400 |
| Adaptive | 672 | 7881 | 2965 | 2769 | 312 |

Adaptive vs fixed epistemic: 10.74% less total energy and 23.42% fewer
extra attempts, with one fewer goal arrival. Passive remains the lower
cost option; extra acquisition spends real synthetic task energy to learn
more. **Return risk is substantial** (312/672 adaptive goal arrivals
have no route back from final position; 400/673 fixed epistemic). These
are post-goal returnability failures, not task-arrival failures. No
promotion into default native runtime.

Random-null late abstention is complete for four explorer modes, but
transient incorrect model support remains: adaptive 22/240 active worlds,
epistemic 23/240, uniform 28/240, novelty 26/240, passive 30/240.
Three adaptive and three epistemic new candidates admitted in null;
zero late coverage does not mean the whole null phase was safe.
No universal null detection or calibrated causal conclusion.

Each pooled learner computes 46,080 feature rows/13,824,000 estimated
operator MACs across all release worlds. Adaptive scores 101,136
expert/key pairs, fits 54 times over 15,216 total fit/select/cal rows.
Those are method counters, not wall-clock throughput. No native
language benchmark performed.

Release was first run before replacing the planner's repeated score
evaluation with TicketRiskPlanner. The entire 192-world seed 97 replay
after replacement matched the first result exactly (all trial records
and work counters). Existing RFC-01–07 audit JSONs are byte-identical
to RFC-07 evidence. New CI runs final cache implementation across all
five seeds and retains all eight audit files. Broad regression gates
below are set from this release, not independent hypothesis tests.

## 7. Limits and future directions

No guarantee of autonomous world-boundary detection, no discovered
relations or latent contextual sensor, no universal causal identification.
Novelty/disagreement and escape are proxy scores. Context drift may occur
inside a world, while RFC-05 conflicts remain sticky. Protected seed and
finite recent/expert/replay budget may saturate. On-policy biased evidence
can overfit or give false confidence even with grouped validation;
full-graph evaluator is inaccessible to deployed learner. Post-goal
exploration can strand organism; preserve goal when requested, test
return-constrained information routes next. No native energy measurement,
memory RSS/latency, speech/perplexity, training throughput or GPU claim.
