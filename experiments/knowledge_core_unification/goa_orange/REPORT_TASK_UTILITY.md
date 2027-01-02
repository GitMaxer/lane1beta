# CSA51 — Controlled causal task-utility orientation

**Positive conditional mechanism, negative universal default.** Direction
of a local geometric chart is learned directly from observed randomized
task utility. It is not inferred from source proximity or sensor
correlation, and it is not a native organism/physical-world result.
All action identities here are harmless abstract 2-D simulator directions.
The model outputs only an explicitly labeled candidate numerical score and
choice; no HKB fact or action execution.

## Locked controlled experiment
Six seeds, two independent local regions, four environment laws (48
panels). Trial context x in a 2-D grid, explicit candidate action a and
goal g in 2-D direction catalog. Some context combinations, action
directions and goal directions omitted entirely from FIT/CAL; all their
individual components represented as appropriate. Actual one logged action
per trial randomized uniformly over the allowed catalog, paired baseline &
intervention outcome simulated, measured delta and scalar task utility
g·delta + observation noise recorded. FIT8 groups ×64 trials=512,
CAL4×64=256, HELD4 actor/world groups; per-group independent orientation
offsets and measurement noise. No full counterfactual is observed in
FIT/CAL. The true environment parameters are used only by the simulator,
never provided to fit. Held query source has context+goal+explicit action
catalog; outcomes generated only after prediction commitment. 5 held
scopes (known, new combination, new action, new goal, all-new), 32 query
tasks ×4 groups per scope. Full held potential-outcome matrix evaluated
as a simulator audit only. Controlled randomization permits causal utility
interpretation within these generated worlds; not a claim about naturally
observational data, target source truth, or learning a physical organism.

Rotation world deliberately favors compact orientation; nonlinear and
anisotropic laws retain rotation plus perturbation. Additional stress
control is deliberately arbitrary context-dependent affine shear/sign
change with **no** rotation law, to reveal inductive-prior dependence.
No tuning against held results.

## Utility models and budgets
Local rotor predicts u = alpha g^T R(theta0 + beta·x) a, four float64
coefficients (32B). Fixed multistart bounded nonlinear least squares,
learned exclusively from randomized scalar observed reward. Same-memory
direct constant bilinear g^T W a (32B). Strong common 96B cap direct
context×action×goal interaction (12 coefficients, whole-FIT-group ridge
selection) and equally capped exact expected-utility table (one exact
context/action/goal tuple + compact direct fallback,64+32B).
Strong unconstrained table includes all observed keys (about 14kB) with
full context-ridge fallback, not an unfair unknown action guess. Strong
extra-information vector-effect affine (96B) uses observed paired delta,
then applies goal, explicitly different supervision. Matched shuffled
control permutes intervention action within actual actor/context stratum
while preserving all scalar rewards/goal/context; same fit/budget as rotor.
No action/outcome reconstruction.

Independent CAL compares observed scalar-utility MSE on disjoint random
assignments. Optional selection (not native default): rotor only if its
CAL MSE <= 95% of direct context ridge, else direct context. Both fit
costs charged, serving retains chosen map only (32/96B). CAL relative
reward MSE vs mean also used as HKB numerical qualification.
 
## Held numerical result
48 panels, 9,600 summaries / 307,200 repeated held task predictions
(all arms incl. guard, updates, selection). Mean simulator regret (best
explicit candidate potential utility minus chosen potential utility);
all-new context/action/goal:
| Law | Rotor 32B | Direct const 32B | Direct context 96B | Vector-effect extra 96B | Shuffled rotor | CAL selected |
|---|---:|---:|---:|---:|---:|---:|
| rotation | .0018 | .2070 | .0203 | .0195 | .0994 | .0018 |
| nonlinear perturb | .0053 | .2048 | .0202 | .0225 | .1052 | .0053 |
| anisotropic | .0263 | .2133 | .0310 | .0288 | .1565 | .0279 |
| affine/non-rotational stress | .2333 | .2138 | .0024 | .0024 | .2983 | .0024 |

Rotor optimal all-new 92.1% rotation/85.8% nonlinear, strong direct
72.9%/76.6%; arbitrary affine rotor only5.5%, direct86.1%.
Anisotropic rotor decision regret slightly better despite poorer scalar
calibration, explicit utility-vs-MSE tension: direct MSE .0165 vs rotor
.0224; known regret .0205 vs rotor .0062. CAL selection chooses rotor
12/12 rotation,11/12 nonlinear,2/12 anisotropic,0/12 affine. Thus
simple model-family selection prevents catastrophic mismatch in these
controlled conditions, but is not a proof of causal utility transfer,
source reliability or native behavior. All-new full table fallback
equals strong direct; no hidden key completion. Evidence favors compact
orientation only when task dynamics have that structure.

## Retention under new utility observations (separate numerical experiment)
At fixed available facts, initial fit uses old subset; additional 4
disjoint independent actors ×32 randomized trials introduce omitted
combinations/actions/goals. Independent protected panel has 64 explicit
old-context/goal tasks per law/region/seed, all 6 candidate interventions
actually simulated and observed in randomized order with measurement
noise. Only old decisions matching observed best are protected; no
HELD outcome or unseen task enters guard. Fit updated rotor on union, then
choose maximal fixed interpolation step among 1,.75,.5,.25,.125,0
preserving all protected argmax decisions; wrapped orientation intercept,
no extra serving parameter storage. Finite explicit protected inventory,
not invariant over arbitrary unobserved state or exact factual guarantee.
2,275 preexisting protected decisions, unconstrained re-fit preserves
2,227, guarded2,275/2,275 exact. Separate whole protected acquisition
384 measurements/panel and update fit128 rows charged. On all-new tasks
guarded regret rotation .0021, nonlinear .0040, anisotropic .0246,
affine .2307 (unconstrained .0021/.0040/.0246/.2305). Guard preserves old
choices but cannot compensate wrong model family. No HKB activation of
incremental guard; numerical study only.

## Actual strict HKB controlled fixture
Three explicit typed predicates: actual trial record (context, measured
action descriptor, goal, measured delta and observed utility), independent
explicit trial→assigned action identity, action catalog→action descriptor.
Current exact trial/assignment packet origins, typed role/time/scope,
matching observed actual assigned action identity and descriptor, same
actual source group per trial record+assignment, FIT/CAL actor and
actual source independence. Catalog group not counted as trial evidence.
Assignment fact attests recorded intervention identity only; randomization
is controlled experiment protocol, not inferred from source agreement.
Local region proof binds exact current frame/packet manifest, FIT/CAL
partition/group assignment, model policy, coefficients and calibration.
Query reads only typed observed task state/goal, uses exact explicit
catalog candidate packets already re-read as support, no held outcome
query, no graph search and no unobserved candidate discovery. Missing,
foreign or duplicated assignment/catalog, wrong query role, identical
utility tie and stale/forged model refuse candidate; numerical scores
are not facts and cannot execute an action.

Each region independently fits current support, so a same-value actual
trial source revision in one region invalidates only its proof; other
region current predictions and decision receipt SHA exact unchanged.
Shared catalog source changes would correctly invalidate both, not be
treated as independent witnesses. Candidate tie is numerical uncertainty,
not an arbitrary action preference. Exact cold proof requalification.
Actual HKB fixture is synthetic authored controlled intervention evidence,
not native organism inference.

48/48 final replay prediction commitments exact, including CAL selection and
guarded updates. Initial five focused tests pass: actual typed assignment/provenance
binding, foreign candidate and revoked assignment refusal, exact cold and
region-local equal-value source revision, finite protected old-choice guard,
and actual HKB CAL selection choosing rotor in rotational controlled world
but direct context in affine controlled stress. 25/48 selected rotor32B,
23/48 direct96B; mean retained model62.7B, excludes proof/source receipts.
Fit timing for complete control family median170–310ms depending on regime;
separate update+guard median43–53ms (shared CPU, not hardware/energy).
All repeated seed/actor panels are controlled experimental repetitions,
not independent factual witnesses. Affine stress deliberately reuses a
common nonrotational law across randomized worlds.
Actual HKB benchmark 3 seeds ×2 regions ×4 qualified arms (rotor/direct
constant/direct context/CAL selection),144/144 numerical choices served
and exact cold,72 local source revision stale and72 unrelated current
choices/receipts exact. Controlled rotational query oracle regret rotor
and CAL-selected .000955, direct context .03650, direct constant .15775.
All arms same140 support reads (66 record+66 assignment+8 explicit
catalog) and141 current calls including actual query state; ~222.6kB
current receipts in average, no query outcome read. Median current
per-query runtime~205/208ms rotor and selected,181ms direct context,
209ms constant on shared CPU; no source or latency win. Strict current
source proof dominates compact model size, not hidden cache. Sixth
focused test confirms near-zero observed goal refuses tie and shared
catalog source revision invalidates both dependent region proofs.
Final 6/6 focused tests pass.
