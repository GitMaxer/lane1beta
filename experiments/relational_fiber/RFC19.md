# RFC-19 — Adaptive Compositional Semantic Manifolds & Evidence-Calibrated Operator Routing

Status: detached, opt-in. Integrates RFC18 fitted bank and the common
Unified Knowledge Core source-witness contract, not native activation.
No default changes, no teacher-conditioned addressing or speech claim.
Target multidimensional bce7df6f994b2b6bd4ae556a661ea0c33542552c;
depends on intake PR #73 (9eaf6be5118d93a0ab826393e6731f87fac44f44)
and research issue #72.

## 1. Conditional manifold, stable anchors

Keep immutable RFC18 operator frame, source bytes, fitted bank and
directions. Treat role/context as an independently supplied two-axis
cue per observed action group. Each axis is binned negative/neutral/
positive/missing. The joint cell is bounded; credit pools at global,
individual-axis and joint levels with hierarchical shrinkage. Geometry
does not authorize an identity, row, trace or truth. This is a finite
conditional manifold of ordered transformations in existing coordinates,
not autonomous axis discovery or arbitrary high-dimensional topology.

Issue rank version by prior-only contextual credit; latest is only a
tie-break. Repeated actions share one assigned version in the closed
path. For v versions per group and G groups, complete enumeration
costs v^G. Instead extend partial group assignments one group at a
time, keep exactly the best <=4 scored partials. Add one primary-path
rival for each ambiguous group; deduplicate. At most 4+6=10 full paths,
horizon <=6, versions <=4/group, no future information in search.
For each unique ordered prefix, compute transformation and propagated
RFC18 radius once. Invalid prefix (nonfinite, state box >8 or risk >.5)
is cached as invalid: never issue or reward its descendants. Score
complete endpoint forecasts by normalized exp(4 * prior_score).
This soft forecast is a weighted mixture of full trajectories, not an
average of individual physical actions, and weights are not calibrated
posterior probabilities.

## 2. Delayed evidence and sequential protection

For each ambiguous group, compare primary to one full alternate
substituting that group's version at ALL occurrences. One actual
endpoint gives once-per-group signed advantage:

    a = (L_alt - L_primary) / max(L_alt, L_primary, 1e-10)

Update two versions over four bounded cells (global, axis0, axis1, joint),
discount .80. No extra updates from beam width or repeated occurrences.
No credit for invalid paths. Raw, hard, persistence and issued losses
plus all shadow operations are recorded. Regret is only against issued,
persistence and evaluated complete candidate paths, not a global oracle.

Let raw mixed prediction p, start x, actual endpoint y, delta=p-x.
Observe world-normalized correlation E[delta*(y-x)], squared direction
E[delta^2] and paired raw improvement (L_persist-L_raw) after actual
closure, normalized by max(raw loss, persistence loss, 1e-10).
Maintain decay .82, pooled and fixed availability/horizon strata.
Require >=4 effective pooled worlds, >=1 local, pooled and shrunk local
skill both >.035. Prior-only alpha is clipped cross/energy minus .10,
with support shrinkage. Issue:

    prediction = x + alpha * (p-x)

Hard/beam policies are separate matched controls. Fast guard comparator
adds a three-positive-observation veto after a prior raw harm <-.15,
recovery requires raw skill >.08, neutral does not clear veto;
alpha cap .65. It trades reliable-regime coverage for rapid protection.
The gate is a heuristic paired-loss controller, not a statistical
confidence or worst-case guarantee. A first wholly unobserved adversarial
shift cannot be anticipated perfectly from identical prior evidence.

Bounds: RFC18 bank must contain only fitted-world journal (no prior
path feedback); keep original bank and digest; 256 route worlds, combined
RFC18 512 worlds/8192 rows and byte caps; six action groups, fixed
context bins, no live checkpoint. Replay all endpoint journals and
recompute receipts/state; expected bank, frame, source and envelope
digests pinned. Exact same-environment replay. Raw anchors are not
stored; separate audit before/after stores, including separate digests,
ensure even issue geometry hash contains no future anchor bytes.
The initial development fixture used the RFC18 shared store but digest
never entered scoring; separating stores left every numeric summary
exactly identical. CPU timing deliberately not byte-identical.

## 3. Actual common-core bridge

See ../knowledge_core_unification/operator_routing/README.md. Actual
receiver KnowledgeCore and WitnessFabric classes pinned by SHA256.
Source-only input roles, immutable query cue registrations, exact current
issued witness objects with distinct declared groups, occurrence and
revision, same owner/process/thread/task, scope epoch, measured start
frame and tick, one-shot exact ticket, matched actual endpoint. Does
not call query/target retrieval. No target identity, fact digest, source
ID or teacher value used for arithmetic. Historical dependencies stay
current; epoch/revocation quarantines disposable credit session,
including prior dependencies if direct witness changes bypass epoch.
No restore of live authority. Caller must attest actual observation hook;
not cryptographic authenticity or actual native owner/trace evidence.

Blue03 latest intake confirms real held event geometry 15/16 vs key-only
8/16 and position-bound path 15/16 vs static product 7/16 (known
associations, NOT novel graph inference), actual native eventful SLL.
The next seam must use Blue's source-bound orthogonal event/position
operators as an independent fixed baseline, not replace scope/lease
logic or duplicate its experiments. Blue03S exact rank-one protection
is a separate native writer feasibility result, not a learning success.
RFC19 can propose source-qualified contextual modulation, but actual
selected ReadLease/FactSlotRegistry, writer timing and native actual
terminal physical evidence remain required before native promotion.

## 4. Controlled experiment (prospective protocol)
See RFC19_PREREGISTRATION.md. Initial pilot seed2101, original three
normal and three direct-shock held seeds; strict shock persistence gate
failed (+14.96%). Fast guard proposed after this negative result,
then fresh six seeds evaluated. Do not mix development and final data.
Final normal seeds 2203/2207/2213; shock 2221/2237/2239; 120 held paths
per seed, 24 independent rows, 4--6 hops, all four groups ambiguous,
8 accepted versions using 2 independent directions per seed. All
six noise fits refused. 9*7*40=2520 fit/select/calibration paired rows
per seed including rejected noise. Final 720 worlds, 17,280 row events
per policy, 2880 paired group comparisons; 23,040 registry credit
updates per new policy (four strata/two versions per group, not
independent additional evidence).

| Model | Mean MSE across 720 worlds | Issued nonzero / 720 |
|---|---:|---:|
| Persistence | .000263485393 | 0 |
| RFC18 shared scalar cue (different input) | .000514734499 | 720 |
| Hard (identical per-group cues) | .000403106007 | 720 |
| Ungated beam | .000297585035 | 720 |
| Guarded | .000233192746 | 329 |
| Fast guard | .000243117446 | 166 |
| Dense guarded | .000233490901 | 330 |
| Dense fast | .000243153747 | 167 |

Fast guard -39.69% vs matched hard, -18.30% vs beam, -7.73% vs persistence.
Ordinary guarded has better overall error (-11.50% vs persistence) but
worse abrupt-shock behavior. RFC18 receives only one shared cue by its
interface; comparison -52.77% is descriptive, not isolated architecture
gain. No universal precision/coverage superiority.

| Phase | Persistence | Ordinary guard | Fast guard |
|---|---:|---:|---:|
| Reliable | .000262586155 | .000149936839 | .000189953955 |
| Mixed | .000266644887 | .000257661324 | .000265832594 |
| Missing | .000251647723 | .000263732337 | .000257971004 |
| Deceptive (combined) | .000271932680 | .000290834148 | .000273936401 |
| Deceptive after missing (normal) | .000267157480 | .000267157480 | .000267157480 |
| Deceptive immediately after reliable (shock) | .000276707881 | .000314510817 | .000280715322 |

Direct shock: +13.66% ordinary, +1.45% fast; excess error reduced 89.40%,
but **strict noninferiority gate FAIL** even with fast guard. Each shock
seed issues nonzero on the first harmful world only (one of 24), versus
four for ordinary guard. Missing regime also slightly worse than
persistence across both suites; retain fallback. Fast guard not a default.

Complexity: 144 vs 576 retained coefficients per memory, -75%; 3,985
unique candidate routes vs 11,520 complete assignments (-65.41%);
13,907 actual prefix operator calls vs 19,933 evaluating the same
visited paths separately (-30.23%). Six-group unit control 64 possible
assignments, <=10 complete forecasts and <=38 partial expansions.
6,169,152 factorized vs 22,172,544 dense accounted multiplies including
full candidate shadow, raw mixture and persistence blend (-72.18%).
Counts exclude fitting, geometry observation, Python/bridge/audit
overhead, guard scalar arithmetic. Not measured physical energy or
end-to-end acceleration. Recorded CPU harness timings include Python
and in guarded fast include replica verification, not matched wall time.

Thirty midstream replay restores across final six seeds, 18 saved
trained/mid/final checkpoints plus 2 source-final checkpoint envelopes.
Actual learned RFC14->17 source retained (seeds1951,1973; prior verified
source construction; fresh plane/path RNG), 96 held 2--5-step paths,
2304 row-events, two ambiguous action groups, six exact restores;
source bytes unchanged. MSE .000082913785 vs persistence .000348540470
(-76.21%) in a controlled identifiable 2D evaluator plane. Raw shared
readout error <=8.88e-16; shared atom+decoder proxy1792 versus
materialized1536, so do not select shared execution by default here.
No proof of autonomous syntax, n-dimensional natural language
generalization or native learned generation.

## 5. Reproduce / promote only after evidence

Python3.12.16 locally NumPy2.3.5, SciPy1.17.0, scikit-learn1.8.0,
single thread. CI pins versions.
    python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    python experiments/relational_fiber/routing_audit.py --out normal.json --checkpoint-dir normal
    python experiments/relational_fiber/routing_audit.py --shock --seeds 2221 2237 2239 --out shock.json --checkpoint-dir shock
    python experiments/relational_fiber/source_routing_audit.py --out source.json --checkpoint-dir source

342 relational tests (13 new), 8 actual receiver source bridge tests.
All negative/positive results retained. Research PR only; no main.
Follow-up: RFC20 source-qualified position-conditioned operators, with
Blue03 event/path orthogonal transform controls, source-current native
observation hooks, equal-angle context sham, token/teacher-independent
issue, guard calibrated on held regime shifts including abstention cost,
actual full-vocabulary free EOS, retention and physical readout evidence.
Do not start a parallel competing native writer. Coordinate current
Blue/native retained-span and UKC/CA3 source authority work.
