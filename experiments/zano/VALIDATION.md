# ZANO Wave 17 validation

Observed local execution, not a verified checkout of this branch. Git clone failed DNS resolution. Local copies may differ from repository bytes.

- unittest discovery: 46 passed, 0 failures, 0.014 s.
- Graph chemistry 6, adaptive dynamics 7, metabolic wiring 8, living connectome 8, temporal connectome 8, sparse mesh 4, event scheduler 5.
- CSR beta warning observed.
- audit_long.py: peak 5.029670986367307e-07, final 2.597154650230138e-07.
- audit_tensor.py, single-thread CPU, FP64:

| N | scalar ms | tensor ms | ratio | max error |
|---|---:|---:|---:|---:|
|32|0.6082|0.0380|15.99|1.1102230246251565e-16|
|128|8.2020|0.0569|144.08|1.1102230246251565e-16|
|256|30.8230|0.1083|284.70|1.1102230246251565e-16|

These are primitive benchmarks, not native Flat speedups. No CUDA, full suite, unified tensor engine, or learning-quality validation in this run. Prior pass claims without execution logs should not be treated as evidence. Next gate: exact branch checkout, complete unittest discovery, unified engine ablations and scalar parity.

## Issue #17 admission repair — 2026-12-27 (exact checkout)

Base research HEAD `1c53820a688e066c67ec6a45eadcece232fb2c63`.
This section supersedes the earlier unpinned test counts, not native
acceptance. **144 PASS, 1 CUDA SKIP** at the final CPU checkout, including
22 new regression tests. No changes to native `ziwago/`, trainer, master
weights, or main. The old Wave28b replay remains pinned and independent.

### Fixed/verified in the experimental owner

- Tensor and scalar engine stage every result before commit; invalid drive,
  finite-input transport overflow, invalid initial values, clock mismatch,
  and invalid public diffusion now fail without advancing state. Tensor
  admission uses one aggregated host check per tick, including signals
  that might otherwise saturate to finite outputs. Trusted kernels remain
  separate. The scalar event heap is forked before proposal and committed
  only after validation.
- Ring history public lag/buffer/snapshot are copies; reset, validated
  restore, geometry and tick/cursor are tested. Private read views are
  synchronous-only. Sparse projection retains stable per-contact IDs even
  when CSR sums duplicate delivery coordinates; `with_weights` stages a
  new projection. The sparse reference explicitly uses delivery-time
  weights; the static scalar transport captures weight at emission. They
  are equivalent for fixed weights, not during in-flight plasticity.
- Canonical deterministic edge coloring + symmetric (Strang) split
  replaces input-order splitting. A 128-node chain uses **2 groups**
  instead of 127 consecutive groups. Coefficients cached for 1 ms; scalar
  topology schedule cached; tensor boundary checks fused. This is a new
  second-order integrator, not bitwise equivalence with old first-order
  diffusion, not exact on overlapping graphs.
- Explicit `observe` then `apply_credit` APIs separate pre/post activity
  from late signed external error and DA. Preserve older coincident-error
  functions as legacy experimental controls. 600 random scalar/tensor
  credit intervals agree to 1e-13; no native learning owner modified.
- Opt-in `Mesh(budgeted=True)` reserves ATP based on a causal load forecast,
  allocates actual per-contact proposals, charges accepted signed weight
  changes only once, and records receipt. Default historical control
  remains available. Predicted charge is not a measured biological law.
- Glial held intervals substep at ≤1 ms (explicit max interval guard);
  1/10/100 ms held-drive partition agreement at physical 1 ms resolution,
  preserving the one-tick onset lag. Arbitrary fractional-step semigroup
  and biological calibration are not claimed.
- Event search is bounded over representable integer ticks (2^53−1);
  scheduler owns its states/queue and accepts explicit target events only.
  No native interval skip permission. Consolidation splits large coupled
  coefficients into convex substeps, remaining in the state/target hull;
  no general mass-conservation or new retention claim.

### Reproducible CPU evidence

Run `python -m unittest discover -s experiments/zano -v` and
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/zano/audit_admission.py`.
CI runs both and uploads the audit JSON. CPU Torch 2.16.0+cpu, FP64.
36 configurations / 10,800 paired ticks, six state fields:
max scalar/tensor absolute error **1.4433e-15**. No CUDA check.

Overlapping three-node diffusion versus `torch.matrix_exp(L)`:
L2 error at 1/2/4/8/16 substeps = .00901743 / .00227047 /
.00056850 / .000142179 / .0000355481. Each refinement ~4x;
edge permutation/orientation exact in checked case, mass error ≤ 8.9e-16.
Glia D-serine at held activity .8 after 1000 ms now exactly .14788752814084236
for 1/10/100 ms partitions. Before fix values differed .14789/.14697/.13403.

Delayed credit: strict pulse then four zero-event intervals and a signed
external error; positive .2→.2030781674, negative .2→.1969218326,
trace-off .2 exactly. These are isolated reference results, not native
generation improvement. At 600 duplicate independent contacts, historical
unbudgeted owner requested .1463117 against .0595 available and accepted
all 600; budgeted owner spent .0595 and accepted 263 with one debit.
Pure allocator checked against exact rational cost on 250 random arms.

Full ZANO CPU tick, B=1, chemistry/metabolism ON, median 3 repeats
×160 measured ticks after 10 warmup ticks, fixed seeded signed graphs.
This includes admission, delivery, chemistry, metabolism and memory:

| N | scalar ms/tick | tensor ms/tick | scalar/tensor |
|---:|---:|---:|---:|
| 8 | .04853 | .22143 | .22× |
| 32 | .33132 | .21716 | 1.53× |
| 128 | 3.75662 | .26050 | 14.42× |

Intermediate uncolored symmetric implementation on the same fixtures took
7.17374 ms/tick tensor N=128, so coloring/caching/fused validation yielded
~27.54× within this diagnostic. The selected symmetric operator ordering
also changed; no exact across-version dynamical parity or native/GPU speed
claim. Small N is still slower than scalar.

### Remaining gates (do not promote whole branch)

- Actual Flat column glial intervention vs H2S factorial and native Mesh
  global NMDA ownership, causal locality before propagation.
- Actual GenesisSynapse/Mesh trace owner and signed delayed event receipts,
  trained native per-contact proposals, authorised ATP debit and rollback;
  toy references do not establish native benefit.
- Structural identity across *dynamic* topology, native Mesh max-winner
  semantics, GPU batching/memory/latency, true native exact equivalence.
- Native replay provenance/forgetting, role-transfer and coverage on new
  held-out families/seeds. External context banks remain research-only.
- Independent G3 A–G and scientific acceptance before activation.


## Wave 31 — capacity-aware recurrent transport (research only)

Base `c0e02e2`. Native Mesh silent recurrence (actual source
`ziwago/cortex/moe_cortex.py`, fixed 0.85 identity / 0.15 graph):
`x_next = clamp(r*(.85*x + .15*W^T*x), 0, 2)`.
For normalized nonnegative rows and no clipping, its total activity is
exactly r times prior activity in real arithmetic. The cap can discard
additional activity at convergent destinations; changing retention
to compensate would alter every source, including uncongested ones.

`recurrent_transport.py` introduces a shadow flux allocator. First decay
x to r*x. Each source offers a fixed fraction m of that activity over its
existing contacts; self offers and structurally empty rows retain their
share. Non-self incoming offers are proportionally gated by conservative
destination headroom (2 - r*x_j). Rejected transfers stay at the source.
Accepted flux is subtracted once at source and added once at destination.
Because incoming <= 2 - r*x_j and outgoing <= m*r*x_i, the output lies
in [0,2] and sum(output) = r*sum(input), up to floating-point roundoff.
Normalized rows are required within 1e-6 tolerance and normalized in the
shadow; this is intentionally a changed operator, not bit-exact native
parity. Two duplicate slots remain distinct offers. The conservative
headroom can underutilize destinations whose outgoing traffic frees
capacity simultaneously. This is a mathematical activity budget, not ATP.

Separate opt-in chemical mobility m in [.05,.50] permits a retention-
matched ACh/NE experiment, nominal .15. Parameters are phenomenological;
native ACh also changes retention and must be separated in a factorial.
No pool, weight, owner clock, trainer, readout or checkpoint is modified.
The shadow is defined ONLY on recurrent proposals in isolation, not
zonal-vs-recurrent competition or eligibility. Before activation, define
accepted flux eligibility, source winner semantics, chemistry owner,
ATP costs, disabled-path exact state/RNG and native rollout/rollback.

Local standard-library tests: 8/8 pass (200 seeded randomized graphs,
capacity/mass/edge permutation, dead rows, duplicate slots, sham,
invalid inputs, unsaturated control); no local torch. Reference-only
audit, 16-node directed chain, 10 ticks, fixed retention .70:
all arms total mass .0282475249. At >=4 hops the normalized mass is
.00102850 / .04996980 / .76200541 (mobility .05 / .15 / .46363636).
At the source it is .59873694 / .19687440 / .00197058. High mobility
trades localization for propagation; this is not a learning-quality gain.
Forced 32-node hub x=2, r=.92, m=.15: expected post-decay mass 58.88,
native-formula cap 50.484, capacity shadow 58.88; 8.396 rejected and
retained upstream. The stress graph is intentionally artificial; native
random topology incidence and actual native FP32 comparison run in CI.

Run `python experiments/zano/audit_recurrent_transport.py --reference-only`
for pure evidence. Full command without the flag executes the real
disposable CorticalSynapticMesh.integrate for 12 configurations ×12
ticks, plus one forced hub; retains original weights, compares native
FP32 output to shadow baseline FP64, and reports saturation incidence.
CI uploads JSON; no native/GPU speed, retention transfer, language,
or learning qualification claimed.


## Wave 32 — innovation-gated temporal resonance (research only)

Base `793fd70`, no native source or checkpoint writes. The existing
`ReferenceInvariantLagPLVRouter` computes delayed phase differences and
a directed-transfer proxy from abs(delayed centered rate × current
centered rate); this is not a conditional causality test. The existing
`Transport` captures the delay at emission. This wave adds only a
read-only lag admission and phase bonus proposal, not a second router.

`resonant_wiring.py`: separately fit AR(1) + observed nuisance histories
on chronological training data, then evaluate candidate signed lag
coefficients against the target residual on fixed target rows. Train-only
lag choice; validation uses a gap of max_delay+1 and the frozen model.
Require minimum gain .05 and winning margin .025 in both segments;
validation may veto but cannot pick a different lag. These thresholds
are engineering hypotheses, not statistical significance or biological
parameters. Short, constant, nearly deterministic innovation and shape /
nonfinite data are explicitly rejected. Nuisance provenance is caller-
owned and must be available by its timestamp. AR(1) can underfit longer
autocorrelation, nonlinearity or other common drivers.

A phase offset is fitted on training, checked on later timestamps, and
can grant at most +20% gain only if the independent rate criterion
passed. Phase cannot select or rescue a lag. Constant shared additive
phase shift is invariant; time-varying mixing is not guaranteed. The
integer delay may move one tick per independent approved window,
default-off; in-flight events retain their original delivery timestamp.
There is no physical ATP debit, new active gain, graph mutation, or
native learner integration.

Local 11/11 new tests (NumPy FP64); 32 independent seeds per arm with
candidate delays 12..45, 1400 observations, frozen thresholds, gap:
planted delay 32/32 accepted and exact, independent 0/32, observed
delayed common driver (provided as nuisance) 0/32, periodic alias 0/32
despite median prediction gain .999997, changed lag after train 0/32.
**Hidden common driver 32/32 accepted**: an explicit non-identifiability
counterexample. Observational prediction cannot establish causal
wiring without intervention/experiment. Median planted held-out residual
error reduction .702885. Observed nuisance are synthetic known source
signals, not a claim that the real organism provides all confounders.

Existing Transport trial, five independent synthetic training windows:
delay 14→15→16→17→18→19; frozen 64 new pulse times aligned 64/64
vs 0/64 fixed 14 ticks (mean absolute timing error 0 vs 5 ticks).
An already emitted event delivered at 14 while new event delivered at
20. Target is synthetic timing, not free language or retention.

Run `python experiments/zano/audit_resonant_wiring.py --reference-only`.
Full audit invokes the actual `ReferenceInvariantLagPLVRouter` with
12 balanced synthetic histories (4 seeds × planted/common/periodic),
1200 native calls each; consumes actual rate/phase ring snapshots and
reports native matrix observations, conditional acceptance and proposed
delay without modifying the owner. The balanced compensator columns
are intentional fixture controls, not checkpoint traces.
CI installs existing project dependencies before unittest and uploads
the audit JSON. Native adoption requires authentic episode traces,
source intervention and sham/polarity/time controls, ATP/transport/clock
ownership, no duplicate plasticity, eligibility provenance, exact
disabled-state identity, and matched independent G3 gates. No native
learning, speech, GPU performance or activation claim.


## Wave 33 — Causal Synaptic Genome (research shadow)

Base `38c140c`. Native REM sprouting uses free slots / target activity;
native recurrent slots have no independent physical delay owner. This
wave studies a single active-slot destination replacement, not a
second native learner, not an actual REM install, and not a delay/ATP
schema. `Genome` freezes target, conductance, slot generation and
protection. One approved swap increments only the changed slot's
generation, preserving all row conductances, active fanout, and other
identities; rejects protected, inactive or duplicate-active targets.
Generation is shadow metadata, not yet native checkpoint identity.

`plan_repair`: evaluate matched source-ON and source-OFF/sham replays,
with the same exogenous trajectory. Compare their differential output
to an explicit recorded reference response. In this experiment the
reference is the intact synthetic topology before deliberate lesion,
not a token/answer oracle or an available production tape. Train-only
candidate choice (minimum .1 relative effect error improvement, .05
relative margin, max 64 alternatives). Later disjoint episode IDs can
only veto the selected candidate, never select another. Require no
sham regression beyond tolerance and mean traffic proxy within 110%
of baseline in both splits. Same fanout and conductance budget are
exact; traffic is sum of preactivity × weight over recurrent contacts
and time for ON+OFF, not ATP or measured compute. Disabled performs
no evaluation. No live owner/weights/clock/eligibility writes; the
reference/evaluator must enforce authentic provenance and matched
before-images, which exact episode ID checks alone cannot prove.

Local 10/10 tests. Synthetic recurrent max-winner reference: six nodes,
four ticks, 24 train / 24 heldout episode IDs, 32 independent seeds.
Change one initial contact from intended target 2 to damaged target 1.
Common driver controls source pulse and distractor zonal input, while
the true destination has an independent intermittent zonal competitor.
Matched correlation control selects maximum absolute first-tick
activity correlation on the intact train traces. Paired repair
restores intended contact 32/32 vs correlation 0/32; median heldout
paired-response MSE damaged .001507415935, correlation .000439630947,
repair 0 (reinstates known synthetic original). Median traffic ratio
.9811498 vs damaged; no ATP saving claim. A further 32/32 deliberately
masked cases abstain: no measurable defect under winner competition.
This is observability, not proof the hidden contact is unnecessary.
Tests cover changed validation objective (no alternate choice), sham
and traffic veto, tied candidates, protection, generation, invalid
geometry and episode provenance.

Run `python experiments/zano/audit_causal_genome.py --reference-only`.
Full audit repeats matched trials on actual disposable native
CorticalSynapticMesh.integrate, 4 seeds × normal/fully masked, fresh
owner per ON/OFF replay, same topology/weights within each replay,
4 physical ticks, no learner calls; records replay/tick counts and
actual native activity, including max-winner competition. Audit uses
synthetic inputs, lesion, and known intact response, not real checkpoint
recovery or trained-language transfer. Native promotion needs true
episode before-images and intervention/sham provenance, structural
slot/eligibility invalidation and transaction owner, multi-contact
interaction and budgeted probe scheduling, ATP accounting, independent
task retention/learning, rollback and G3 qualification. No active
activation, main, ongoing trainer or master weight changes.


## Wave 34 — budgeted collective structural repair (research shadow)

Base `f9f280a`, no active native graph writes. Wave 33's single-slot
paired intervention cannot restore a serial path requiring two
complementary edits. This wave proposes simultaneous groups of up to
three active-slot destination replacements, with immutable before/after
images, generation increment exactly once per changed slot, final-row
duplicate check, protection and same weights/fanout. Two-slot destination
exchanges can be validated atomically without invalid intermediate maps.
`apply_shadow` / `rollback_shadow` compare full structural snapshots:
not a native runtime transaction, checkpoint or bitwise state rollback.

`plan_groups` uses predeclared candidate ordering and finite groups
(max 256). Count each paired ON/OFF episode evaluation against a hard
pair budget; pre-recorded reference responses are excluded. Reserve
full baseline+winner validation before search. For partial candidate
episodes, nonnegative summed squared effect error, sham error and
traffic are lower bounds on full totals. If partial effect exceeds
min(best complete feasible error, baseline*(1-min_gain)) +
baseline*min_margin, the candidate cannot be a qualifying winner or
ambiguity competitor; or prune when partial sham/traffic already exceeds
the respective complete bound. Strict comparisons with conservative
FP64 slack. Exact decision on the finite candidate list, assuming
deterministic episode-independent evaluator (not general graph optimum).
No approval if the budget exhausts before all potentially admissible
groups are evaluated. Train selects; heldout only vetoes. No ranking
from heldout, no native ATP ledger, no unbounded combinatorial search.
The objective is only predeclared terminal paired-response error in
this audit, not all population states, language or a biological fit.

Local 11/11 new tests, including 100 randomized screening-vs-exhaustive
decision comparisons, budget and margin/tie cases, simultaneous slot
exchange, protection, stale apply/rollback, invalid provenance, validation
veto. Synthetic eight-node, five-tick serial path 0→1→4, two planted
broken edges; 24 train / 24 heldout episode IDs, 48 predeclared candidate
groups (12 singles, 36 pairs) and 32 seeds. Singles admit 0/32; joint
repair 32/32 exact reference terminal response. Exhaustive uses 1224
episode pairs (includes baseline+validation) vs screened 504 in every
unmasked seed, 58.82% fewer, same winner/error (median damaged heldout
MSE .000187933→0). 36 groups pruned by bounds. At budget 76, abstain
32/32, no unsafe partial selection. 32 fully masked seeds: no measurable
terminal defect, abstain for both; terminal silence not evidence that
intermediate contacts are irrelevant. Synthetic known intact terminal
response is not a production reference or an answer oracle.

`audit_structural_repair.py --reference-only` for pure model. Full CPU
audit repeats eight cases on the actual disposable native
CorticalSynapticMesh.integrate, batches each independent pair of ON/OFF
episodes into forward-only B dimension (shared weights, newly created
owner, no learner calls). Compare B=1 arm replays and batched terminal
response + per-episode traffic across all 49 damaged/candidate graphs
on four episodes; timed median of 3 interleaved comparisons on 24
episodes for intact fixture. Eligibility is batch-averaged by native
owner; NO claim of equality for credit, RNG, full state, or training.
Cost measures include fresh native owner creation; no CUDA or native
end-to-end acceleration claim. Actual native source timelines, full
population side effects, stale trace/clock/ATP transactional owner and
real G3 transfer still required before activation. Main, trainer and
master checkpoint untouched.


## Wave 35 — adaptive horizon certificate (held Mesh, optional observation)

Native Mesh fixed-input recurrence is F(x) = clip(max(z, A x), 0, 2),
A = retention*(.85 I + .15 W^T). Nonnegative normalized recurrent source
rows give induced L1 contraction q <= retention (allowing measured row
rounding). ACh changes the contraction rate via actual native retention.
For the current x, residual s = |F(x)-x| plus a declared per-coordinate
arithmetic disturbance, the error to **every** future state over h ticks
is bounded in L1 by sum(s)*sum(q^j, j=0..h-1). Tighten peak error using
max per-destination source coefficient (including aggregated duplicate
edges and identity), and the infinity contraction only if q_inf < 1.
The latter condition is not assumed for convergent meshes with hubs.
The FP32 model is conditional on bounded numerical perturbation; real
arithmetic proof is not a GPU/platform roundoff proof.

`HeldWindow` records feature-enabled, complete event schedule, held input
horizon, chemistry and topology. Fail closed for physical/source/trace
consumers, unknown schedule, unsealed owners, or a scheduled event at
or before the horizon. These are explicit experimental prerequisites,
not yet authenticated native owner receipts. No physical clock advance,
runtime hook, dynamic state replacement, learning change, or generation
change. Only an advisory for optional approximate *value* observation;
it must never suppress even a single mandatory tick. Both mean L1 and
peak thresholds are mandatory. No assertion about winner IDs, decoder,
eligibility, ATP, or full state equivalence. Bounds use an extra sparse
projection; runtime savings have not been established.

Local 9/9 additional tests (including 75 random maps with all future
prefixes, hub noncontraction in infinity norm, declared disturbance,
event vetoes, and invalid input). Reference audit: 36 held cases, 4 seeds
x 3 widths x 3 retention values, fixed 64-tick budget and tolerances
.001 mean / .005 peak. 36/36 admitted, 1265/2304 proposed optional ticks
(54.90%), max observed errors .00086202 mean/.00351816 peak, zero
violations; naive one-step residual stop violated the tolerances in
24/36. Mean admission ticks at retention .525/.70/.92: 10.17/19.08/57.33.
A scheduled late pulse changes peak by 1.0; the event guard vetoes.
Reference statistics are not native timing or quality claims.

Full audit: repeat 36 held synthetic profiles on actual disposable
CorticalSynapticMesh.integrate (two zones; actual ACh chemistry snapshot;
B=1; 8/32/128 populations; three contacts per source). A separate
zero-state native probe obtains fixed clipped zonal drive. Check every
native FP32 step against the declared disturbance envelope and every
future prefix against admitted mean and peak bounds. Execute all native
ticks regardless of advisory. Capture source and eligibility divergences
explicitly. Run with `python experiments/zano/audit_adaptive_horizon.py`
(`--reference-only` for NumPy-only audit). Native acceptance, errors,
trace changes and counts are emitted in zano-adaptive-horizon.json.
Main, trainer and master checkpoint unchanged. Live event provenance,
owner isolation and native optional-consumer protocol, CUDA conformance
and net cost measurements are prerequisites to future activation.


## Wave 36 — Dual-Time Neurodynamics (isolated exact FP32 Mesh replay)

Wave 35 showed that small activity variation does NOT imply stable source
or eligibility. This wave does not use a residual threshold. On a
disposable CPU B=1 Mesh, replay an explicitly supplied contiguous list of
held input/chemistry epochs. Clone the native owner and all input tensors,
validate CPU FP32 geometry/ranges, graph indices, bounded clocks and
complete schedule. No live owner/learner/callback/telemetry, NE prediction
error, topology edits or GPU. Chemistry is a recorded fixture, not a
simulation/skip of the physiological owner. Exact bit comparison on a real
native tick witnesses F(x)=x (including signed zero) under identical
deterministic inputs. An epoch boundary always executes native integrate
again, irrespective of the preceding fixed point. If no exact equality,
use all native ticks. Never use Wave 35 value-only receipt as admission.

At the fixed point, all next activity, winner/source IDs and chemical
readout fields are fixed by the same inputs and unchanged population
state. Compute the native source-gated zonal and recurrent edge drives
once using the exact native expressions; both eligibility tensors still
execute the ORIGINAL FP32 mul_(.85), add_(drive), clamp_(0,8) once per
trace-only tick. Reconstruct each frame on request and rehydrate the
isolated Mesh clock/counter for the next epoch. This is not a native
`integrate` patch, external physiology update, or training-state
transaction. No approximation in either native trace tensor. Preserve
original owner untouched. Tests compare all recorded fields, both
eligibilities, both graph maps, activity and counters bitwise (integer
fields exactly) at all ticks or terminal as appropriate.

Separate optional analytic trace queries: E(k)=clip(.85^k E(0) +
(1-.85^k)/(1-.85) u,0,8). For constant nonnegative u and initial
trace in [0,8], clipping the unclipped solution is exact in real
arithmetic (a saturated coordinate cannot leave the cap under the
same drive). FP32 arithmetic allowance is conditional on round-nearest,
separate multiply/add and finite data; not a bitwise or platform proof.
Analytic trace never replaces owner state. Random 64 cases × 128 prefixes:
8,192 checked, maximum error 4.13246e-6, max bound ratio .277575;
8/8 additional local unit tests (random real and FP32 prefix checks,
saturation/decay, snapshot copies, query order, malformed inputs,
noncontiguous event schedule, tiny residual and signed-zero controls).

Full CPU audit: 27 explicitly synthetic episodes (three seeds, widths
8/32/128, dense/mixed/silent held profiles), four 128-tick epochs with
ACh/release/ATP/input changes; 13,824 baseline ticks. Nonzero initial
activity and both historical traces. Independently compare every
physical Mesh observation, both eligibility traces, all terminal
owner fields listed above and exact initial-owner preservation. Check
analytic query errors during every eligible trace-only segment. Explicit
late pulse after quiet fixed point and chemistry change wake the owner,
tiny residual control does not admit, schedule gap rejected. Report
number of reused projections vs trace ticks; actual total logical Mesh
ticks unchanged. Endpoint-only CPU timing median 3 interleaved repetitions
per profile, identical seal/deepcopy included, no capture or analytic
observation. Report both gains and slowdowns; not an end-to-end speedup,
CUDA, learning, retention, speech or energy claim. Bounded replay is not
authenticated live owner provenance; owner isolation, scheduler fences,
mandatory read consumers, external chemistry/ATP and native full-organism
transfer still require separate validation. Run
`python experiments/zano/audit_dual_time.py` or `--reference-only`.
Main, trainer, generator, master checkpoint untouched.


## Wave 37 — Metabolic Compute Scheduler (causal probe budget)

Wave 36 exact held CPU replay is the only fast-path authority. No
approximate activity or eligibility is installed. A scheduler changes
WHEN a native bitwise fixed-point witness is checked, never WHAT
constitutes a witness. Mandatory native integrate on all ticks until
admitted, at every event boundary, and for all rejected/budget-exhausted
ticks. Both native FP32 trace updates still execute on every represented
Mesh tick. New policy is opt-in in the isolated replay only; default
Wave36 behavior unchanged. No live owner/physiology/learning hook.

Policy inputs are current native ACh-dependent retention, mean local
release gain ATP/(1+(Ado/.35)^2), fraction of actual zonal winner support,
and mean absolute residual on a failed native probe. Only current epoch
and earlier observations are available to the policy. Residual decay
time using retention and FP32-scale target is a *heuristic*, NOT an
error or convergence bound; strong qualified zonal drive caps cadence
more tightly. ACh/ATP/Ado affect actual cadence. Hard per-epoch 16
checks, max gap 24 (only while budget/remaining opportunity allows),
minimum 4 remaining ticks and explicit break-even work-score guard.
Missing a witness loses optimization opportunity, not correctness.
Counterfactual comparison: full native vs every-tick witness (Wave36)
vs periodic 8 vs metabolic, identical native replay and event geometry.
Declined probe counters and all actual probes recorded; no silent skip.
Score is omitted projection units minus declared .05/check and
1/admission; only a configurable work proxy, neither watts nor ATP
consumption nor measured compute cost. No platform acceleration claim
from score alone; measure wall time separately.

Local 10/10 tests (chemistry/residual, budget, cadence, event reset,
economic guard, clock fail-closed, 200 seeded randomized schedules).
Reference synthetic 128 schedules, 16,405 logical ticks, 1,356 probes,
63 admissions, zero admission before a supplied exact witness. Not
native performance or accuracy evidence.

Full audit: 36 newly seeded held episodes, widths 8/32/128, dense/mixed/
quiet/switching regimes and 48/96/128/192-tick variable epochs, 16,704
logical reference ticks. Compare every captured Mesh frame field and
both FP32 traces, terminal checked owner fields and original-owner
preservation across all four modes. Compare retained/lost trace-only
opportunities, witness checks and budget refusals. Chemistry controls
change only ACh or ATP/Ado at fixed initial state, wiring and input,
measure actual native chemistry features/cadence. Explicit Wave35
optional-value admissible but bitwise nonfixed control: zero trace-only
ticks. One-check budget and expensive setup veto, future-event
counterfactual identical prefix decisions. No native skip from a
Wave35 receipt. Bench endpoint-only wall time median of 5 rotating
runs per profile, 128 width seed37, all modes identical seal/clone,
without capture or analytic check overhead. Report gains and losses
versus both full native and every-tick witness; no claim of supremacy
over periodic heuristic, whole organism, CUDA, language, real ATP or
learning. Run `python experiments/zano/audit_metabolic_scheduler.py`
(or `--reference-only`). Authenticated live owner/event provenance and
full-organism transfer remain prerequisites. Main, trainer, generator,
master checkpoint untouched.


### Wave 37 first native result and budget-reservation correction

Commit b531458, CPU audit 52137710428, artifact 17987157293,
SHA256 cc3d28dafe472ca10c2bdfbaf498d7edd2c73e1f72b77eb67d64782a0f37a351.
36/36 exact per-frame and checked owner parity in every mode; 16,704
logical ticks. Full/native every-probe/periodic/metabolic native calls
16704/11038/11428/14007; trace-only 0/5666/5276/2697; checks
0/10912/1383/1882. Original metabolic lost 2969 trace-only ticks versus
every-tick witness and had 5975 budget-exhausted refusals vs periodic
959. It was slower than both alternatives on all four endpoint timing
profiles (dense/mixed/quiet/switching: 1.328/.969/.972/1.067x vs full).
**Negative result:** chemistry-only cadence is NOT a speed winner, and
a shrinking residual spent probe budget before late FP32 fixed points.
Fixed stride wins the declared work-score in this experiment. Actual
chemistry controls valid: ACh .525→.92 changed first gap 5→24; native
ATP/Ado release gain 1→.075 changed first gap 4→23. Wave35 optional
certificate cannot admit exact reuse; guards pass. No change to native
correctness.

Add independent `metabolic_reserved` mode (original retained as
control): after failed check, reserve the remaining tokens over the
remaining affordable horizon, gap=max(chemistry heuristic,
ceil((last_affordable_tick-current_tick)/checks_left)), capped by
max_gap. Budget remains hard; if coverage infeasible, budget wins.
No mandatory tick is delayed; no attempt to infer actual ATP energy.
Two extra local tests pass (12/12 total): fixed point at tick 160/192
missed by original early-exhausting policy but found by reservation,
chemistry still changes reserved cadence. New independent confirmation
uses seeds 43/89/137, otherwise same declared profiles and widths,
compares all five modes; endpoint timing on new seed43. Chemistry
controls unchanged seeds to check actual intervention and reserved
mode. Record both positive/negative data; no claim that reserved mode
must beat periodic or every-tick checking. First audit artifact remains
separate and linked above. Retain all safety gates and disabled
production integration.


## Wave 38 — Adaptive Neuroenergetic Arbitration (measured selected-only cost)

Wave37b confirmed safe fixed-witness reuse but the chemical schedule did
not beat the simple periodic/every-tick alternatives in measured CPU time.
Keep four exact modes: full, every-tick witness (Wave36), periodic and
reserved metabolic (Wave37b). Exclude original unreserved v1 from arms
because it was dominated in prior controlled audits; it remains in
Wave37 comparisons. The new isolated controller chooses ONE mode per
held epoch, sees ONLY its actual elapsed nanoseconds divided by logical
ticks, and never authorizes reuse. All native exact witness/trace/event
guards remain in the existing replay. No production imports, owner
callbacks, live physiology, learner, GPU, approximate commit, or ATP model.

Current causal context: exact Mesh width/zones/fanout, horizon bucket,
current input event density bucket (not a profile label), estimated
native ACh-dependent retention and ATP/Ado release gain bins using
identical chemistry expressions. Context is only an economic feature;
not a fixed-point proof. Native control verifies retention and local
gain with fixed input and graph and changed chemistry. Cold/expired or
capacity-limited context starts full. One outstanding decision identity
and exact selected timing; 2 samples/arm minimum, recent window 5,
max age 64 decisions, hard 48 global and 12/context alternative
exploration, no reset of budget after drift. Local median and MAD
empirical guards, 3% margin, 2 committed-choice dwell, two consecutive
large slowdowns of same arm reset context evidence to full; not a
confidence interval or guarantee of regret or optimality. Bounded context,
history and decision count. Timing learning is endpoint-only; capture
is separate recorded-choice replay. Static comparison uses the same
per-epoch seal/clone and original exact native trace loop, no context
selection overhead for static; outer actual wall time includes
arbitration/context extraction and receipt handling. Elapsed selected
mode alone updates cost model; no oracle or counterfactual cost fed back.

11/11 local tests: identity, bounded local/global exploration, context
isolation, stale/overflow fallback, drift no budget reset, margin/dwell,
invalid data, identical prefixes. Reference-only deterministic
injected-cost experiment 180 decisions/34 explorations/3 drift resets,
total adaptive cost 7,685,880 vs best constant periodic 8,153,347
(5.73% less), oracle 6,523,410 (adaptive 17.82% higher).
Phase 2 adaptive 4,106,083 vs periodic 3,934,849 (4.35% worse).
These are constructed costs, NOT measured native timing or learned
speech. Report negative phase as well.

Full CPU audit on new seed38 width32 alternating density/chemistry and
seed151 width128 blockwise transitions; 60 held epochs ×64 ticks per
workload. 3 rotating timed repetitions of every static mode + fresh
adaptive policy; each selected decision recorded with past estimates,
observed cost, reason, and exact replay counters. Check final listed
owner fields bitwise against full in each repetition and initial owner
untouched. Re-execute first actual chosen decision stream with capture
and independently full native capture, compare every frame and both
trace states bitwise (7,680 ticks total). Measure whole schedule wall
time including exploration/selection costs and report actual
speedups/slowdowns vs full and post-hoc best static. Chemistry,
invalid-mode veto. Results are hardware-specific, not whole organism,
CUDA, learning, speech, physical energy or ATP improvements. If static
wins, report it directly and keep research-only. Run
`python experiments/zano/audit_neuroenergetic_arbitration.py`
(or `--reference-only`). Main, trainer, generator, master checkpoint
untouched.


## Wave 39 — Neuroenergetic Meta-Memory (guarded selected-cost persistence)

Wave38 audit bdeedaa: 7680 frame parity ticks, 6 timed endpoint
parity reps; adaptive 1.135/1.133x vs Full at widths32/128 but slower
than best static always by 4.19/5.62% in elapsed time. All CI passed.
This wave stores timing evidence only, not owner/checkpoint/weights,
events or synaptic traces, and never authorizes reuse. All native exact
witness, event boundary and FP32 trace-update checks unchanged.

Bounded canonical JSON schema with SHA256 payload checksum (integrity,
NOT cryptographic authenticity; trust source). Strict type, size,
duplicate-key, finite range, context/sample order, config, cumulative
exploration/drift ledger and schema checks. Import atomically fail-cold
with explicit reason. Exact measured-cost domain: source file hashes
(including native Mesh and all cost/replay modules), Python/Torch/dtype/
determinism/platform, CPU model/capability and thread/affinity settings,
same endpoint timing protocol. Fingerprint is conservative compatibility
not proof of identical performance. Graph digest is provenance only:
transfer across unseen wiring with same context geometry is experimental.
Source producer and parent digest preserved. Logical observation age
and explicit idle gap, wall TTL (default 1h), reject future clock;
inherited original timestamp preserved across exports (cannot renew
prior TTL by reserialization). Compatible memory preserves accumulated
exploration counters; rejected bank creates explicitly new cold
controller. No automatic replenishment within compatible lineage.

Two measured target Full anchors (default) compare against source
baseline, symmetric ratio 1.5. Candidate incumbent alternate must
pass one real target measurement, normalized by target/source Full
ratio, and 3% benefit vs target Full. Full incumbent has no alternate
promotion. One target lease bounded by 32 context visits and max
observation age, existing drift detector invalidates; mismatch, budget
or expiry retires inherited samples and resumes Wave38 with fresh
target samples and unchanged counters. A new alternative never executes
on imported cost alone except the explicit budgeted validation probe.
Target economic decision, not a confidence guarantee. Full-only priors
from incomplete exploration are cold unless previously validated.
Endpoints measured; replay recorded choices with capture separately.
Default Wave38 API unchanged; optional exact type controller only
in isolated replay, reports per-run exploration delta.

Local 14/14 new tests (checksum/schema, duplicate keys, incompatible
runtime/config, future/TTL/age, anchor/candidate mismatch, lease/drift,
no lifetime budget reset, fresh unknown context, no export pending,
parent and origin retention, repeated transfer with two anchors).
Reference-only injected costs: two 36-decision target stages after
45-decision source; cold/warm 1681238/1374881 and 1926638/1734488;
second stage detects anchor mismatch after injected cost shift. NOT
native timing or actual energy.

Full CPU audit: widths32/128, distinct calibration seeds391/397,
45 held epochs x64 ticks; two unseen target wiring seeds per width
419/431 and 439/449, 36 x64 ticks each (blockwise and shuffled).
Three rotating timed repetitions of full, always, cold Wave38 and
warm; warm time includes actual runtime signature, disk read,
checksum/validation, construction and entire replay. Export actual
first warm run for next target, never fastest or future selected.
Store source/target banks and parent/file digests in artifact (synthetic
cost metadata only); record graph provenance, lease/rejection events,
native/trace counts, exploration deltas/lifetime and actual timing.
Include source calibration time separately and charge export time in
two-target total; report cost if source was dedicated calibration vs
already-required earlier execution. Recorded first warm and cold
decisions independently capture all 9,216 target ticks against full
and compare both trace states/frame fields bitwise; 12 timed endpoint
parity repetitions and original owners unchanged. Signature mismatch
control rejects. Run `python experiments/zano/audit_neuroenergetic_meta_memory.py`
(or `--reference-only`). Keep negative timings, no live production
activation, CUDA, learning, speech or actual energy/ATP inference.
Main, trainer, generator, master checkpoint untouched.


### Wave 39 first native result and Wave 39b validation-ledger correction

Commit dc06716, audit 52141950198, artifact 17988938152, SHA256
4b4b99cbfd2820860956e63347cf2335bc0b79ab2d005b6e2cc31f6db7bd91e2.
238 PASS / 1 SKIP; all three workflows success. 9,216 exact captured
logical ticks and 12 endpoint parity repetitions, incompatible
signature rejected. Width32 target419 cold/warm .821296/.817513 s;
target431 .822008/.921583 s, 0 trace-only ticks after lifetime discovery
budget blocked known candidate validation. Width128 target439
.860919/.845885 s, target449 .866957/.839124 s. Cold/warm checks of
alternative arms per rep 18 vs 6/0/7/1. Width32 two-target wall time
1.643304 cold vs 1.739658 warm including export (negative); width128
1.727875 vs 1.685590 (positive). Dedicated calibration 1.029331 and
1.195288 s is NOT amortized in two target sessions. Always native
witness still faster on all targets. Important negative: conflating
discovery budget with revalidation resource blocked an already known
candidate on the second unseen graph.

Wave39b separates cumulative discovery tokens from separate lifetime
validation tokens (24 global, 4 per context). Only actual measured
candidate probes consume validation, no free reset. Both ledgers
validated on import, fixed validation limits, memory schema v2 (v1
artifact retained and explicitly rejected by v2). No automatic upgrade
or expanded discovery budget. Candidate still requires target Full
anchors and actual benefit; no bypass of exact witness/trace gates.
15/15 local tests, including exhausted discovery but successful candidate
probe, and independent validation limit persists across another save/
load, raised limit rejected. Native control calibrates dense source
seed509 width32 with exactly 6 discovery tokens exhausted, transfers
to unseen seed521 dense target, verifies one real validation even though
discovery remains 6, checked terminal parity. Independent confirmation
source seeds463/467 and target479/491,499/503, same predeclared metrics
and three rotated reps, records both cumulative validation and discovery.
No claimed speed superiority before measuring. Same isolated scope.

## Wave 40: Native admission and causal evidence

Research-only correction wave. No active hooks, trainer, runtime state schema,
GPU job or default behavior changed. The previous Wave33–35 offline promotion
is independent; Wave40 does not promote or activate these experiments.

### Wave36 — owner seal and independent captured frames
Prior counterexamples: an instance-bound native integrate override was silently
skipped, and reconstructed frames shared mutable activity/source/chemistry
tensors/telemetry. The closed owner schema rejects unknown instance state,
overridden methods/helpers, noncanonical tensors and shared owner storage
before cloning. Capture now owns each frame's tensor/dict buffers independently.
Selective eligibility capture is explicitly a frozen set of recorded tick IDs;
nonplastic observations still advance both native FP32 trace recurrences.
Every held input boundary still runs native integrate at least once.
Endpoint replay does not allocate captured snapshots.

New `audit_wave40_settlement.py` contrasts endpoint-only versus endpoint and
actual SLL settlement, using the native Mesh, native SLL predictor/local credit
and native Mesh.learn (NOT a mocked learner). Three seeds (17/29/53) × three
widths (8/32/128), four held 32-tick epochs (dense, silent, different dense,
mixed). Three interleaved repetitions of full versus accelerated capture and
settlement, with selective plastic samples, nonconstant phasic DA and NMDA,
eventless controls, signed nonconstant native SLL credit, actual normalized
accepted weight L1, all Mesh fields and SLL tensor/counter/RNG state exact.
Wrong chemistry tick and reused credit fail before changing either state;
no-capture control updates readout but not Mesh. Report frame payload bytes
and capture-only vs capture-plus-settlement harness wall time separately; frame
payload does not equal process peak RSS. The cloned source remains unchanged.
No apical/router histories fabricated: receiver IDs deliberately empty. This
is a genuine isolated Mesh→SLL→Mesh boundary, not a full native living dwell
or a transaction/rollback guarantee for a whole organism.

### Wave39 — strict memory schema v3
The historical v2 bound only two validation limits; relaxed TTL, anchors or
lease policy could revive an expired prior. v3 persists the entire six-field
MemoryPolicy, rejects v1/v2 and all policy changes (including relaxation),
and validates both cumulative ledgers even on TTL expiry. A valid expired
same-policy lineage has no transferable samples/leases but retains discovery
and validation expenditure. Different policy/domain/schema is not a continuing
lineage; checksums are corruption detection, not authentication or a durable
anti-fork global budget. Exact target witness remains independent. No reuse
of old cost evidence without full revalidation.

### Wave31 — native-slot accounting, real graph incidence
Optional individual contact receipts preserve (source, slot, target), including
parallel edges: offered = accepted + returned. Per-source/target incoming and
outgoing arithmetic reconciles post-decay numerical activity. Actual native
zonal-only and native recurrent+zonal controls distinguish accepted transport
before competition from flux reaching a recurrent-selected destination.
Native eligibility or ATP settlement is NOT changed. `audit_wave40_transport.py`
includes ordinary native graph controls and a private read-only anchor mode
that requires an independently saved trusted receipt and verifies full runtime source and file
hash before and after. On the existing G3 anchor's 1024-population, 4-contact
fanout graph (4096 live contacts; zero dead rows; max weighted incidence 2.75),
the anchor's actual recurrent state is silent. Artificial uniform saturation
at retention .92 has native recurrent mass 1871.476 versus candidate 1884.16
(the exact expected post-decay mass); 133.185 offered mass is returned to
source. Random and competing-zone controls found small rejected offers even
without native clamp loss. No source changes in those 12 one-step profiles;
some accepted precompetition flux is overridden by zonal input. This is
geometry/stress evidence, NOT evidence of prevalence in real training, actual
ATP expenditure, or generation gain. Checkpoint bytes must remain private.

### Wave32 — paired intervention gate and first arrival vs peak
`interventional_lag.py` tests a previously nominated lag on independent,
balanced randomized source perturbations. Each trial has matched intact and
cut-path owners plus each owner's sham. Signed max-stat randomization controls
the registered family. Reject absent, competing, leaky or nonsignificant
effects. The first detectable arrival is a distinct diagnostic from an
unambiguous peak: neither permits retiming a live event. All arrays require
verified experiment provenance; the API does not authenticate causal receipts.

The actual disposable Transport queues pass 32/32 planted controls; the passive
association accepts all 32/32 hidden-common-driver controls but intervention
rejects them all. Wrong lag, alias and cut-path leakage controls each reject
32/32. A native Mesh direct-source perturbation at extant recurrent slots
(3 seeds, 64 randomized paired trials × 4 arms × 8 physical Mesh ticks each)
detects direct arrival on tick 1 in 3/3 while the larger integration peak
prevents an unambiguous lag admission in 3/3. First detectable arrival must
not be mistaken for the largest response. Native owners are unchanged; the
prior lag=1 is a synthetic nomination, not a live router discovery.

### Remaining gates
- Do not use any accelerated replay on a live owner before G3 paired
  integrated-clock consumer/chemistry/learning boundaries, actual rollback,
  whole-runtime signatures, wall time and peak RAM, and CPU/GPU equivalence.
- Capacity transport needs actual training incidence/winner and accepted
  contact semantics, causal benefit, and owner-native energy settlement
  if energy is claimed. No second payer or duplicate state.
- Intervention tests do not establish benefit from phase/delay changes.
- Scheduler/metamemory not default while best-static and amortized economics
  are unfavorable or unverified. Report measured null and negative results.

## Wave 40c — Neuroenergetic Memory Consolidation

Independent continuation **after** Wave40 native admission (preserved).
The explicit isolated CPU experiment now starts on the empirically strong
exact Always witness mode instead of repeatedly paying for Full discovery.
Full remains the independent reference for every correctness comparison.
The baseline choice is an economic hypothesis, NOT a new reuse certificate.
No default activation, trainer hooks, owner/checkpoint/state changes, new
plasticity or physical energy accounting.

One graph-level verdict per (full context, exact mode, graph digest). An
exact receipt can nominate, never admit, an alternate. Broader geometry
(width/zones/fanout/horizon bin) can nominate across chemical/density bins
only with unanimous positive prior votes from >=2 distinct other graph IDs
and >=2 distinct contexts. Negative exact votes inhibit both another
discovery and transfer while retained; any conflicting broad vote vetoes
hierarchical admission. Graph hashes are provenance, not authenticated
independence or a correctness certificate. No repeated samples from one
graph treated as a multi-graph consensus.

Selected-only required epochs: at least four context visits and two real
recent Always anchors, then two real, separately budgeted candidate
measurements (periodic, reserved, full). Worst candidate rate must exceed
best baseline rate in performance by >5% in elapsed time, and conservative
projected savings (shortest horizon in bin, finite 12-visit lease) must exceed
observed excess cost plus an **assumed** 20us/epoch selection reserve. This
is a heuristic cost gate, not a proof of net amortization, statistical
confidence or counterfactual cost; exact replay still independently guards
all native state. Slowdown during a lease immediately invalidates it,
records an inhibitory vote and returns to Always; bounded age/lease expiry,
no unchecked renewal. Short horizons do not probe. No separate calibration
run or access to future contexts; all selected cost samples advance actual
required held epochs. Controller lifetime discovery and revalidation
budgets are separate, finite, per-context and global, no automatic reset on
drift, expiry, negative evidence, or eviction. Incomplete probes spend
actual tokens but cannot publish evidence.

Separate canonical JSON schema: bounded record and context ledger count,
complete policy/config/runtime domain binding, checksum, graph digest,
lineage parent, strict fields/types, per-record source timestamp/session
age, deterministic oldest eviction and atomic fail-cold on corruption.
TTL/logical expiry drops votes, preserving both ledgers for compatible
lineage. No automatic migration of Wave39 v3 timing banks. Checksum is
integrity, NOT authentication, anti-fork accounting or a portable runtime
performance guarantee. Session-clock expiry checked at load/start; lease
also bounded by logical age. All timing metadata only.

18/18 new local unit tests (46/46 including Wave38/Wave39 regressions):
two-probe exact and hierarchical admission, independent graph/context
support, vetoes, drift and bounded lease, assumed overhead gate, distinct
limits and partial probes, TTL and age without budget reset, schema,
identity, provenance and capacity. Reference injected-cost control:
four required 18-epoch sessions; total selected 5,665,271 versus Always
8,987,671 cost units (36.97% less), hierarchical nomination in third
unseen context. Fourth deliberately shifted context: 1,686,572 vs
1,379,722 (22.24% more); negative probe correctly rejects lease. These
are artificial costs, NOT measured native timing.

Native audit uses distinct graph seeds 557/563/569 and 571/577/587
(widths 32/128), 36 held 64-tick epochs per session, including new
chemistry/density bins in later stages. Three rotating repetitions of
all four static exact modes, cold Wave38 and continuing consolidation,
with wall time including actual bank read/checksum/runtime fingerprint,
graph hash, selection, observation, serialization and file write.
Promote only rep0 bank to next session, not fastest or oracle-selected.
No dedicated calibration: **charge every session from empty memory**
and compare to best static over the entire lineage, Always, and cold
Wave38. Record positive AND negative results, all probe/lease receipts,
bank bytes and SHA. Every repetition compares endpoints against native
Full, initial source unchanged. Capture recorded choices independently
against Full per session, both FP32 trace recurrences and all frame
fields (13,824 unique logical ticks, 18 timed endpoint repetitions).
No CUDA, peak RSS, full organism dwell/learning/speech, physical energy,
or production promotion inferred from this experiment. Run
`python experiments/zano/audit_neuroenergetic_consolidation.py` (or
`--reference-only`). Keep experimental unless measured benefit survives
cost, topology, integrated native consumer and hardware gates.

## Wave 41 — Predictive Metabolic Intelligence

Wave40c native result (0eebb7d; run 52170586444, artifact 18000563092,
SHA256 11afe5ef374d17ffb2884bffb52b1264d38bc688564e0ac75b933bd722dcab1a):
13,824/13,824 frame ticks, 18/18 endpoint repetitions, 270 PASS/1 SKIP.
Aggregate cold Wave38 5.148812 s, consolidated 4.932520 s, static Always
4.775637 s. Discovery 62 vs 108; no alternate admitted. Negative memory
transferred, but positive hierarchy remained injected-only; no promotion.

Wave41 changes the *search for a native exact witness*, not the native
physical recurrence. Predict only whether/when it is worth checking.
A delayed check runs every native step before its first eligible check;
a sleeping witness search runs **all** native logical ticks and reports
zero checks, not zero computation. Independent bitwise equality on a
current native tick remains the sole admission to exact trace-only
reuse. Both native FP32 trace recurrences, held boundaries, frame
capture, closed owner schema and clone/seal remain unchanged.

Causal current zone profile preserves each zone's density bin, actual
native ATP/Ado gain bin and routing weight bin, plus exact held tick
count, geometry, ACh-dependent retention and global release bins. No
future features or averaging of asymmetric zone chemistry. >64 zones
fall back to Always; bins are economic predictors, not a local recurrence
or zone-independent state shortcut. All timing learned from selected
real required epochs, on a single disposable sealed graph; no
persistent cross-graph Wave41 prior, no extra calibration or probes
executing an alternative counterfactual on the same live epoch.

Three recent every-tick sentinels per profile are the only onset
samples. A sentinel's first eligible bitwise witness is observed
exactly; absent witness is **right-censored** at the final eligible tick.
All three censored nominate no-check sleep; consistent late onset
(range <=4) nominates delay at minimum observed onset minus two ticks,
only if >=8 checks can be avoided. Delay checks every eligible tick
after first probe. Two selected candidate epochs must each be >2%
cheaper in wall time than the minimum of the three measured sentinel
costs. This is a conservative empirical gate, not a confidence interval
or a counterfactual benefit guarantee. Candidate measurements include
current profile, choice and execution/receipt construction; observe
and all other overhead are included in complete schedule wall time.
A delayed witness at the first delayed check is left-censored: veto
regardless of apparent speed. Never use delayed/sleep receipts as onset
samples. Immediate cost veto for a slow candidate or lease; inhibit the
profile for this session. At most two actual trial epochs per planned
lease by default, 3 lease epochs and 5 consecutive un-sentinelled visits
per profile, bounded observation age, 18/4 global/per-profile trial
epochs and 32 profiles. Budget not replenished. When a complete trial
cannot be funded and no active trial/lease remains, permanently revert
to unprofiled Always within the session. After six unpromising
sentinels/capacity observations, four unprofiled Always epochs suspend
the controller and resume sentinel collection; this is **not** sleep of
the native owner. Even while dormant every native safety check applies.
No metadata persisted to trainer or checkpoint.

17 local new controller tests, 63/63 including Wave38–40c controller
regressions; 3 native contract tests included in CI (recorded sleep
executes all ticks, exact trace capture, asymmetric chemistry profiles,
invalid contract and no-profile budget bypass). Injected cost control:
selected 1,316,980 vs Always 1,338,660 cost units; 664 vs 1043 checks.
Deliberate earlier-onset phase costs 73,340 vs 51,940; left-censor veto.
These are constructed costs, not measured native timing.

Native audit: predeclared random-wired Mesh 32/128 seeds 601/607/613/617,
36 x64 held epochs each, repeated quiet/dense transitions and asymmetric
zone chemistry. Three rotating repetitions of each one-seal Full,
Always, periodic, reserved, predictive; compare old split/seal-per-epoch
Always separately to avoid attributing engineering savings to prediction.
All endpoint fields exact against Full and unchanged original owners;
record first actual predictive plans, then capture full independent
physical sequence and both eligibility recurrences (9,216 unique
logical ticks, 12 endpoint comparisons per mode). Report selected
wall time, all checks/native/trace-only ticks, trial/lease/idle counts,
profile and observe timings and all negative economics. Native
manufactured identity-contact controls independently verify delayed
prediction when settlement really is late, earlier fixed point under
same current profile vetoes the left-censored receipt, and an
all-censored profile attempts sleep but runs every tick. Both controls
record full-frame exact parity; cost gate may reject, never demand a
native speedup. They test mechanism, not prevalence on trained graphs.
Run `python experiments/zano/audit_predictive_metabolic.py` (or
`--reference-only`). Keep experimental unless measured native benefit
beats fair static baselines and integrated consumer/hardware gates.
No CUDA, actual ATP, peak RSS, full organism learning/speech or main
change inferred. No changes to master checkpoint, trainer or generator.

## Wave 42 — Factorized Neurophysical Dynamics

Wave41 native result (ec05c3e; run 52173719759, artifact 18000409676,
SHA256 80ab790367b55513f009d8acfa2547932ddfc808ee8e823bfe9b3e9a038f58b3):
9,216/9,216 frame ticks, 12/12 endpoint runs, 832 further manufactured
control ticks, 290 PASS/1 SKIP. Predictive 2.808201s vs Full 3.183823s,
split Always 2.903799s and fair one-seal Always 2.783480s. 19,259 vs
22,701 checks, 23,397 vs 23,385 native ticks; five leases, 36 cost and
three left-censor vetoes, 58 unprofiled idle epochs. Still 0.89%
slower than fair Always. No default promotion.

Wave42 deliberately changes the work of the isolated research replay
rather than the witness-search policy. No changes to native production
Mesh source, trainer, generator, checkpoint or live owner. Explicit
single-thread CPU eager FP32 B=1, held chemistry/events and frozen
wiring. Existing closed owner/tensor/execution seal clones once before
the schedule. Pin the **entire reviewed native moe_cortex.py source**
(SHA256 782f9d260f5acc81bd7e17e514b2cd44c543c3f2f6ad307fbac036d5b2decb3b)
and original native callable/code identities. Reject source drift,
noncanonical sealed tensor views, unsupported execution/threads or
unqualified owner; this is conservative research qualification, not an
authentication or malicious runtime guarantee. Deliberate requalification
needed after ANY change to that production file.

Each held boundary ALWAYS executes actual native integrate. Prepare at
most one per-epoch field only if more dynamic work follows. Use original
native dense zonal projection helper, identical FP32 qualification
order: routing weight, ATP/(1+(Ado/.35)^2), neutral NE, global release;
same ACh retention, native zonal argmax/tie semantics. Verify public
static winner/chemical fields against actual native boundary. Cache
only the constant field and immutable graph views; no reuse across
boundaries, even identical input. Scratch recurrent field zeroed at
each factorized tick; original scatter order, separately rounded .85
identity/.15 graph/retention, strict recurrent-vs-zonal competition and
both FP32 trace decay/add/clamp updates remain dynamic. No matrix powers,
approximation, reordering, zero-event deletion, or ignored logical tick.

**Ablation A (field-only):** cache pre-mask clamped spikes and static
index/weight views; retain native selected mask, multiply order and
B=1 mean for each zonal eligibility update.

**Ablation B (factorized edge learning field):** for B=1 the native
final_source at any destination is either the static zonal winner tag,
or one of the negative recurrence/silence tags. Precompute two
*actual native* zonal-eligibility results, with the held raw winner map
and with an all-silent map. At each dynamic tick use its actual
nonnegative final_source at each contact target to select the matching
edge value. Each edge's one-row native masked multiply/mean has already
been evaluated in the appropriate template. Distinct slots (including
duplicate targets) retained, no commute of mask with FP32 multiply, no
assumption about signed zeros. Recurrent eligibility still uses current
pre-state/post-state/source map and the original FP32 operations.
Edge table payload capped at 64MiB, fallback to field-only explicitly
reported. Retained cache bytes are counted once by new storage identity,
excluding owner views; not peak process RSS or temporary buffers.

Two execution variants per ablation: all dynamic ticks, or exact
fixed-witness mode. A factorized candidate's equality cannot itself
admit any trace-only projection omission. Instead execute the next
actual native logical tick (if enough horizon remains), require
independent native bitwise equality, then use native _drives to
advance **both** original FP32 traces each remaining tick. Native
boundary equality can admit directly. A candidate/native disagreement
aborts the isolated clone without returning partial state. Source owner
unchanged. Constructed verification case intentionally spends one
extra real native logical tick vs native Always. Capture only exposes
independent tensors; selective eligibility capture changes observation
not dynamics. This is not a live transaction/rollback or a proof of
whole-organism equivalence.

9 new native unit tests: varying chemistry, 1/2-tick boundaries,
both ablations/fixed-witness choices, later native witness, no cache at
already-fixed boundary, duplicate slots/ties/signed zeros/subnormals,
edge cap, selective trace snapshot/storage isolation, injected failed
native verification, pin/contract/threads/endpoint-only. Native oracle
is the original integrator, not a second factorized implementation.
Env without torch can only syntax-check and rerun pure controller tests;
native unit and benchmark run in GitHub CI.

Fair benchmark: one seal in every mode; six random generated graphs
32/2 zones/3 contacts (641/643), 128/4/4 (647/653), 1024/4/4 (659/661).
Normal and independently randomized nonuniform normalized weights, dense,
quiet, mixed, asymmetric chemistry and zero-release regimes; 24 x48
logical ticks for widths32/128 and 12 x32 for width1024. Three rotating
endpoint repetitions of native Full/Always, field-only Full/Witness
and edge-table Full/Witness. Include exact source verification, prep,
verification ticks and all work in schedule time. All endpoints/owner
fields bitwise vs native Full, original untouched. Independent capture
of all five alternate modes against native Full on each workload
(5,376 unique logical ticks, 18 timed endpoint reps per mode);
128 extra logical ticks in two constructed native verification controls.
Count native calls, factorized calls, trace-only ticks, actual native
zonal projections + one preparation projection, prepared edge tables,
verification/witness counts and retained cache bytes. Always compare
one-seal baselines rather than attributing clone/seal improvements to
factorization. No hardcoded speed threshold or fabricated speedup.
Run python experiments/zano/audit_factorized_dynamics.py. New audit
runs early in ZANO CI after units, followed by all prior audits.
Keep experiment isolated until native parity and measured benefit,
integrated consumer boundaries, GPU checks and production source
qualification; no actual ATP, learning, retention, speech or peak RAM
claims from this isolated held-input experiment.

### Wave43 — Event-Driven Neurophysical Intelligence (experimental)

Lift Wave42's per-epoch cache lifetime for this exact source-qualified
single-thread CPU eager FP32 B1 replay. The owner and recorded epochs are
sealed once, topology/weights do not change inside the replay, and no
caller-supplied event hints, cache, timing data, or callbacks are accepted.
No production Mesh, trainer, or default execution path is changed.

* Dirty zones are determined by **raw FP32 bit equality** of recorded
  spike rows, weights and ATP/ADO (including +0/-0). Reproject only dirty
  spike rows with the same native dense ordered scatter; requalify only
  the union of affected rows, or all rows after global p_release changes.
  ACh changes the recurrence retention independently; the recorded load
  channel is not used by this exact native source. Global max is redone
  after any qualified-row invalidation, preserving native winner tie
  order. Reuse across epochs, including one-tick inputs, never implies
  skipping physical logical ticks or inferring unobserved inputs.
* Optional B1 all-on/all-off eligibility tables are independent of the
  winner. Rebuild only affected spike rows, select by exact current
  final_source == zone_id, and keep original masked product/mean
  operations (including signed zeros). No weight update or rewiring in
  this replay; re-seal/reset for any external graph changes.
* Optional recurrent cache: compare the actual prior and current
  pre-state bits. If sparse changes touch a small set of destinations,
  clear precisely those outputs to +0, select **all** their inbound
  contacts in ascending original flattened source/edge order, and
  scatter their freshly rounded products. Duplicates remain distinct.
  No delta subtract/add or reassociation. Dense/expensive changes use
  the full native ordered scatter; identical pre-state uses the cached
  projection. Both FP32 eligibility updates still run every tick.
  Initial deterministic rejection thresholds (1/8 changed sources,
  1/3 dirty contacts) are experimental, not claims of optimality.
* The first candidate and every 32nd subsequent event logical tick
  run a distinct actual native shadow from the identical pre-state,
  comparing all public frame fields and both owner traces bit-for-bit.
  Shadow work is charged to measured time and all operation counters.
  Mismatch aborts without exposing a partial owner. These spot checks
  are not proof for untested inputs or live callbacks. All logical
  frames independently checked in capture benchmarks against native
  Full. No trace-only admission across changed input fields.
* Optional causal compute arbiter: bin by actual qualification-dirty
  fraction and horizon; explore event/native, observe real previous
  epoch ns/tick (including preparation/shadows), EWMA, 10% hysteresis,
  periodic refresh. No future measurements or fixed performance target.
  It may choose poorly on unseen or shifting loads; report ablations.
  Native fallback does not bless stale cache: later event compares
  against last actually prepared sealed inputs and last projected
  recurrent pre-state. 64 MiB retained-cache cap conservatively falls
  back to native; not a peak RSS or allocator bound.
* Wave42's private step accepts optional internal exact recurrent
  projection and ungated edge-table selection. Defaults and existing
  Wave42 tests/benchmark remain intact.

12 new unit tests: 10 native tests across all ablations, precise dirty
rows/chemistry/ACh/load, sparse recurrent destinations including duplicate
contacts and adversarial rounding, alternating native fallback,
cache cap, selective independent capture, injected native verification
failure, contract/source/thread guards and Wave42 regression; 2 pure
causal-policy tests. No PyTorch in local scratch; real native qualification
is GitHub Actions, not a stand-in implementation.

Benchmark: 7 independently generated CPU workloads, seeds
843/857/859 local changing inputs, 863/877/881 dense changing inputs
(width 64/512/1024, 4/8/12 zones, 4/6/8 contacts), and 883 sparse
recurrent identity-contact control (1024/8/4, one-tick epochs).
64 epochs each mixed horizon (local 1/2/4/8; dense 1/2/4), plus 96
one-tick epochs. Eight modes: one-seal native Full/Always, Wave42
Full/Witness, Wave43 field-only/edge/recurrent/adaptive. 3 rotating
endpoint repetitions, all costs including exact native shadows and
adaptive decisions, independent complete native frame/trace/owner
parity and immutable original owner. Report per-regime performance
and explicit negative ablations, actual zonal rows and recurrent contacts
including shadows, not theoretical FLOPs or joules. Run
`python experiments/zano/audit_event_dynamics.py`. CI uploads early
before rerunning Wave42 and prior audits. No mutation of the production
native source; no claims about training, speech quality, GPU, actual
neurochemistry or live graph evolution until independent qualification.

### Wave44 — Synaptic Intelligence & Reverse-Incidence Computing

Research-only compiled extension of Wave43, with unchanged production
Mesh and no default live trainer/organism integration. Existing Wave42/43
source paths are left intact. The linked reverse-incidence index is built
in O(N+E) by descending source/slot id insertion, so each incoming list
is in **ascending original contact order** (including duplicate contacts).
On a sparse population-bit change, the C kernel marks destinations
through the changed source's outgoing contacts and walks only those
reverse lists. Every inbound product is freshly rounded; each affected
destination starts at +0 and adds in native order. No delta subtraction.
Full scatter if >1/8 sources or >1/3 contacts are encountered; unchanged
pre-state reuses its exact projection. Counts include marking visits and
independent native shadow projections, not just fewer multiplies.

One fused C call additionally executes nonnegative B1 recurrence
identity/graph blend, competition (same strict > tie rule), zonal on/off
eligibility selection and both original separately rounded decay/add/clip
trace updates. Projection-only C + Torch step and dense fused ablations
separate benefits. FP contract: Linux x86-64, GCC binary32 SSE, little
endian, nearest rounding, FTZ/DAZ off, no fast math or FP contraction.
Private source hash and ABI checked; no provided executable/path.
Every float input sign bit must be nonnegative (including chemistry and
existing traces); negative zero uses Wave43 Torch Edges instead, not a
guessed scalar signed-zero tie. Unsupported FP/platform/compiler falls
back, and qualification explicitly requires the compiled path. Source
pin mismatch aborts. The C library is compiled once per process from
checked-in pinned source in a private temporary directory; report the
one-time cold compilation separately, include every seal, guard, index
build, routing operation, FFI transition and native shadow in replay
timings. C writes only private detached cloned owner tensors, not
caller or live training tensors; notify Torch of both trace mutations.
No arbitrary kernel dependency, autograd, threading or GPU claim.

Optional strictly validated recorded recurrent contact moves at held
epoch starts (source, slot, new target; immutable tuple, no duplicate
slot at a boundary). On a move, detach the edge from its old reverse list
and insert in sorted order in the new list; exactly those two incoming
lists change, no global rebuild. The next recurrent projection is full
to invalidate old output safely. Weights and zonal topology are still
fixed, no learning-rule change or implicit native total_updates change.
Independent native oracle applies the same recorded topology events
to its own sealed clone. This is a controlled wiring compatibility
experiment, not live structural plasticity. Retained cache limit 64 MiB
(conservative, not RSS), original owner never mutated or returned on
mismatch. First and every 32nd event tick performs real native shadow
from identical pre-state with bitwise frame/trace/owner validation.

13 new tests: 4 local C/NumPy tests (ordered index and patch, malformed
index rejection, partial/full/reused scalar projection bit parity, fused
scalar reference), 9 original native Torch tests (all four compiled
ablations, sparse contacts, signed-zero fallback, subnormal/tie/cap and
vector tails, recorded wiring moves, invalid event contract, memory cap,
selective capture and injected native failure, FP/source guards).
Local scalar comparisons are not native qualification. Native audit
must pass on GitHub Actions.

Benchmark repeats Wave43's seven fixed-graph changing-input workloads
(seeds 843/857/859, 863/877/881 and 883; widths 64/512/1024) with six
modes: Native Full, Wave43 Edges and Recurrent, Wave44 indexed projection
only, fused dense and fused indexed. Independent 1024/8-zone/8-contact
rewiring workload (seed 887, 96 one-tick epochs, 24 boundary events,
72 recorded moves) compares native and the three compiled modes.
3 rotating endpoint repetitions, complete capture/owner bitwise
parity against independent original native integration, explicit actual
contact/wiring/index counts incl shadows, report raw timings, medians,
cache sizes and one-time build cost. Early CI upload
`zano-synaptic-dynamics-cpu` before Wave43 and earlier regressions.
No claim of trained-model quality, speech, physical energy, GPU,
whole-organism speed or default admission.

### Wave45 — Fused Neurochemical Field Engine (research-only)

Extend the exact Wave44 CPU B1 positive-sign domain, with unchanged
native Mesh and Wave42–44 paths. Compile the independently pinned Wave44
and Wave45 C source in a private directory, use strict binary32 SSE
nearest/FTZ-off/DAZ-off/no-FMA flags and check both ABIs and source hashes.
No external executable, mutable cache, callback, or live owner mutation.

* Qualify ATP/ADO gain candidates (direct divide and reciprocal multiply)
  against the native-sized original Torch vector expression for **every
  recorded chemistry snapshot** before executing the sealed replay.
  Charge this work to endpoint time. If neither candidate matches every
  FP32 bit, use the exact Torch gain table, not a guessed approximation.
  Offline chemistry qualification over the already sealed schedule is
  not a live/online admission or a prediction. ACh retention remains
  the original Python float expression; global release and neutral NE
  qualification preserve native multiplication order, including rounding.
* Persistent C cache by raw FP32 bits for spike rows, weights, ATP/ADO
  and effective release. Load is intentionally unconsumed by the pinned
  native source. Rebuild only affected electrical destinations within
  changed zones via ordered reverse-incidence lists. Preserve all inbound
  contacts including duplicates; dense fallback on >1/8 sources or >1/3
  contacts. Sparse projection rebuilds only those qualified cells unless
  gain/weight/release changes require whole rows. Recompute winner across
  all zones only for the union of affected columns; strict first-winner
  tie rule, silence tag -1. No delta subtraction or floating-point
  reassociation. Dense row mode remains an ablation.
* Table mode only updates all-on products for changed sources; all-off
  table is +0 (admitted sign-bit domain). Direct fused mode does not
  allocate either table: evaluate the clamped source product only when
  the actual destination selects its zone; inactive contribution +0.
  Keep both original FP32 decay/add/clip updates every logical tick.
  Negative-zero inputs and unsupported FP/platform/compiler use the
  qualified Torch event path; require_compiled cannot bypass the gate.
  64 MiB retained-cache cap conservatively falls back to native or Torch;
  not a peak RSS or physical energy estimate.
* Measured field arbitration: current exact dirty-zone count (separate
  memcmp probe), coarse bins, explore dense/indexed, EWMA prior measured
  prepare time, 5% hysteresis and periodic refresh. No future timings,
  no approximate dynamics. Dense/indexed switches share valid previous
  spike/field state; this small policy may lose to a fixed mode.
* Wave44 recorded recurrent topology moves supported: local reverse
  incidence update and full next recurrent projection, no changes to
  learning rule or zonal graph. Native shadow at first and every 32nd
  event tick from identical pre-state; abort without exposing partial
  owner if any public field or trace differs. Independent full captures
  against original native integration prove tested trajectories only.
* 12 new tests (3 local C/NumPy and pure timing policy; 9 native tests):
  ordered sparse/dense switches, exact gain qualification/fallback,
  subnormal changes/ties/local chemistry/ACh/load/release, table-free
  traces and retained memory, signed zero/cap, wiring moves, adaptive
  switch, selective capture, injected error, guard and Wave44 regression.
* Nine workloads, three rotating endpoint reps, eight modes: native Full,
  Wave44 fused dense/indexed, Wave45 dense/indexed table, dense/indexed
  direct and measured direct. Seven same fixed-graph loads as Wave44
  (seeds 843/857/859, 863/877/881, 883); new 1024/12/8 random topology
  single-source events (907, 96 one-tick epochs); same recurrent rewiring
  control (887, 96 one-tick epochs, 72 moves). Compile costs separately
  reported, every preflight/prepare/cache/index/FFI/shadow charged in
  timings. Record actual projection contacts, qualified cells, winner
  columns, table products, routing work, gain mode, cache bytes and all
  timings; compare independently against full native per-frame and
  endpoint owner/trace state. Upload early zano-neurochemical-dynamics-cpu.
  No claim of whole organism speed, GPU, actual physical chemistry,
  training/retention/speech improvement or automatic production admission.

### Wave46 — Neuroenergetic Plasticity & Credit Routing (research only)

* Pinned original native mesh SHA-256 `782f9d260f5acc81bd7e17e514b2cd44c543c3f2f6ad307fbac036d5b2decb3b`.
  New isolated CPU FP32 B1 fixed-topology session owns a fresh copy. No trainer,
  checkpoint, generation, live physiology, structural plasticity or main changes.
  Reward routes nonnegative contact traces through native `learn`, including
  native DA/NMDA and original additive update, vacancy protection, whole-row
  rejection and row normalization. Native raw ablation gets the same observed
  last trace, with one tick-aligned receptor sample and scale=1.
* Causal multiscale memory uses observable positive native trace increments
  (after clamp), fast decay .85, slow .975, slow mixture .8. Information lost
  to trace saturation is not recreated. No per-tick snapshots retained.
  Optional event-time local ATP/ADO transmission reliability floor .15;
  recurrent path uses mean zone reliability as experimental heuristic.
  Reward-time DA/NMDA shared across all modes, no inferred future credit.
* Signed consensus from actual post-normalization change, EMA .985; only
  suppress proposals opposing historical sign, strength .8 times consensus.
  Optional, not irreversible consolidation; can hinder genuine remapping.
  Episode boundaries explicitly reset transient dynamics, not learned weights
  or signed memory. Reject external target/support drift; no checkpoint API.
* Budget is L1 absolute proposed delta over both paths before native nonlinear
  update, .035 per reward, max amplification 16. Inactive paths or insufficient
  evidence can underfill. Actual L1/L2/recurrent L1 and wall-clock costs recorded
  separately; neither budget nor gate is measured bioenergy, speed or FLOPs.
  Baselines native raw (unmatched), native last budget, online mean native
  trace history budget (same reward-time gain); ablations dual, dual+chem,
  dual+protection, full. Histories use shared reward sample rather than
  tick-specific retrospective DA/NMDA. Comparing equal pre-normalization
  budget does not guarantee equal actual drift, so report both.
* Fixed synthetic controlled topology: two zones, population 24, fanout 4,
  cue/distractor rows all have opportunities to reach four class destinations;
  random native recurrent graph. Two successive 36-episode tasks (six cues,
  three overlapping with intentionally changed labels). Balanced cue order,
  independent distractors, same schedule and teaching vectors across modes;
  no labels before reward. Six seeds 4601/4607/4613/4621/4637/4643, four regimes:
  short neutral (2–4 ticks), long neutral, long reliable cue chemistry,
  long inverted cue chemistry (10–14 ticks). These external chemistry
  conditions stress the reliability hypothesis; not simulated endogenous ATP.
  Evaluate perturbed familiar cues and three-silent-tick recurrence on
  detached owners, task A/B and shared/unique subsets, every 12 episodes.
  Report paired seed means/ranges/sign counts and full receipts; no performance
  threshold or post-hoc best-mode selection; no evidence of real speech,
  training convergence, clinical neuroscience or real energy savings.
* 7 pure NumPy tests and 4 native tests; native audit and all previous
  regression stages remain in GitHub CI.
  Evaluation computes each cue/jitter population pattern once per checkpoint;
  A/B conflicting labels score the identical pattern, and unique/shared
  groups exactly partition the corresponding aggregate. This also reduces
  redundant native evaluation ticks.

### Wave47 — Adaptive Metaplasticity Intelligence (research only)

* Keep pinned Wave46 native source/learn and all Wave46 tests/audits unchanged.
  CPU FP32 B1 fresh private fixed-topology owner only. Shared streaming bank
  retains exact Wave46 online native mean, raw fast/slow, event-time
  chemically gated fast/slow, and mean gated fast trace (new history-chemical
  arm). Three arms match fixed Wave46 routing without protection; gated mean
  is new and uses observable post-clamp trace increments, not reconstructed
  saturated events. Contact array storage O(edges), 45 bytes/contact including
  target/mask copies, no per-tick snapshots. Current anchor and <=16 prior
  observed-input anchors, no retained cloned owners. Measure tensor bytes
  separately from Python metadata and ephemeral peak memory.
* Six observable contexts: <=5/>5 ticks and first observed active input
  transmission gain relative to later spike-mass-weighted mean (contrast
  thresholds +/- .12). No task ID, environment ID, corruption marker,
  future credit, or evaluation data enters the controller. History incumbent
  starts each context; neutral contexts qualify history/dual, non-neutral
  also history-chemical/dual-chemical. Explore only on preallocated probe
  slots (every second context visit, max 32 per context, min 2 measurements
  per arm, refresh every 8 probes, EMA .30, hysteresis .00015).
  No unseen-arm score or counterfactual learning; unprobed visits use
  incumbent, finite budget can exhaust (no indefinite adaptation guarantee).
* At reward record current credit and score original first active frame
  against one native replay of that input after the actual one learn call.
  Optionally select a different previously observed training anchor,
  replay before/after on detached reset state, compute signed teacher
  alignment (normalized by cue amplitude, chemistry and credit L1).
  Utility=current gain-.5*max(0,-old gain). Old anchor is not held-out
  evaluation data; it is bounded past training input/credit. No alternate
  weight updates. Probe count <=3 per probed reward, timing separately
  charged. Actual gains are noisy/nonstationary and do not prove causal
  superiority over counterfactual arms. One observation updates only the
  chosen arm; quality tests are independent detached probes.
* Dynamic consensus protection starts .20, can rise to .80 with EMA of
  observed retention-loss share. Dominant sparse first observed source
  identifies key (ambiguous inputs unkeyed); sign of received teacher vector
  is considered only at reward. First contradiction scales protection .15,
  repeated same contradiction confirms (2 observations) and releases
  strength to zero for that update, then .15 factor for the next two
  consistent visits. Restore normal afterwards; single challenge that returns
  to prior sign is not a confirmed remap. Bounded LRU keys/anchors; repeated
  wrong credit can still cause false remaps. Not context-aware speech or
  general semantic task inference; contradictory identical inputs cannot
  both map to different outputs without a context representation.
* Same pre-normalization L1 cap .035/update and <=16 amplification as Wave46,
  actual post-normalization change measured separately. Ten modes: native
  last budget, Wave46 history/dual-chemical/full, new fixed chemical history,
  fixed .80 and .20 protected history, same .20 history+remap without probes,
  adaptive no-protection, full adaptive. Fixed shared-bank modes pay shared
  adapter costs; Wave46 history is the strong economical baseline. No real
  ATP/GPU budget or claim of improved speech.
* New six seed IDs 4703/4709/4721/4723/4733/4751. Same native 2-zone
  population-24 fanout-4 controlled cue association and random recurrence.
  Two 36-episode tasks with three intentionally conflicting shared cues and
  three unique cues; four conditions reliable, inverted, switching and
  noisy-switching. Switching 12-episode blocks long reliable/inverted,
  short neutral, long reliable/inverted/neutral. Noise uses independent
  RNG ~15% wrong training targets; identical underlying inputs/true labels
  to switching; held-out eval always uses true labels, only actually
  supplied teacher vector available to controller. Identical fixtures across
  modes and perturbed familiar cue/3-silent-tick evaluation every 12 rewards.
  Balanced metric is mean of A acquisition, B acquisition, A retention,
  not a simultaneous conflicting-cue classification claim. Paired seed
  comparisons to history, all receipts, context decisions, actual/proposed
  movement, probe/owner costs and full evaluation curves. No post-hoc
  threshold or selected regime used for admission. 6 pure tests and 4 native
  tests; upload early Wave47 raw evidence before Wave46 and older regression.

### Wave48 — Contextual Recurrent Engrams (research only)

* Pinned Wave46 original CPU FP32 B1 native mesh and native learn; single
  private owner, same fixed graph, no structural pruning/sprouting or
  production hook. Common context-encoding weights frozen in all modes.
  Explicit independent episodes: base view for prefix, bind only after an
  observed silent prefix tick (>=2 ticks), take actual population state
  (no input marker, task ID, later cue/label or regime passed to recognizer).
  Clear transient eligibility at boundary, preserve recurrent population
  state and monotonic ticks; then one native budgeted History learn call
  per cue reward. This is a staged context-prefix experiment, not general
  live context discovery. Prefix trace is excluded, subsequent recurrence
  still receives native credit. Original source owner unchanged.
* Unsupervised normalized cosine prototype admission (max 2 slots in this
  experiment, min norm .035, accept .88 with .12 separation, novelty .60,
  two matching novel observations, bounded pending candidates; EMA .125).
  Silent, ambiguous, provisional or full/novel unmatched context routes
  to a separate fallback bank. Evaluation freezes prototype/pending
  state and never learns or allocates. The fixed thresholds are hypotheses,
  not a calibrated semantic reliability measure.
* Row memory: one immutable FP32 base plus normalized native absolute row
  overrides. Compact exact arrays store int32 indices and FP32 weights
  only for rows whose bits differ from base; dense ablation stores complete
  weights per active bank. Both materialize the same native tensors,
  preserve target/contact support, row norm, signed-zero bits, and use
  no additive approximation. Cap-12 ablation ranks changed rows by L1
  departure from frozen base, deterministic ties by row index; discards
  whole rows, records discarded L1/row count and effective installed
  drift, explicitly lossy. Retained ndarray bytes (base, support mask,
  overlays) and prototype/teacher signature bytes measured separately,
  not Python overhead, peak RSS or physical energy. Common graph never
  duplicated; native working copy and router costs separate.
* Reward trust: observed dominant cue source (ambiguous unkeyed) plus
  inferred bank, delivered teacher sign only at reward. Bounded LRU 64
  entries, two consistent observations to trust or confirm a change.
  Single contradiction scales *proposal cap* .15 if trusted, .5 if
  tentative; repeated matching contradiction releases normal cap.
  No replacement of teacher, no extra native learn, no hidden clean
  labels. Incorrect repeated rewards can still confirm; report downweight
  true/corrupt counts, actual proposed/installed mass. All modes share
  .035 L1 upper cap and <=16 amplification, but trust arms deliberately
  spend less on challenged rewards, not exactly equal total update mass.
* Four paired conditions (clean, noisy, ambiguous, blind), six new seeds
  4801/4807/4813/4817/4831/4837, six variants global, global+trust,
  context-dense, context-sparse, context-cap12, context+trust. 96 balanced
  interleaved episodes: all six cues have different correct class in
  each of two contexts. 2 zones, width32, fanout4, sparse cue/distractor
  rows have shared access to class nodes, designated synthetic context
  marker source rows project to disjoint populations (controlled wiring,
  no task IDs at route); recurrent graph retains native random topology.
  Observe native state after 2–4 silent ticks, cue and 4–8 delay ticks.
  Noise independent ~15% wrong delivered targets, clean/noisy identical
  input and true-label tapes. Ambiguous condition independently replaces
  ~22% context pulses by equal mixture, ~13% by silence; blind always
  silent. No artificially supplied task identity or future reward.
* Detached held-out evaluation uses alternate marker source rows reaching
  same controlled populations with different weights, cue/marker amplitude
  jitter, 2–5 silence ticks; evaluate direct and 3-silent-tick recurrence.
  Joint accuracy requires strict correct classification of BOTH conflicting
  labels under their respective contextual probes. Blind primary eval
  identical absent marker for both; additional absent/mixed/unknown probes
  for every mode. Physically identical paired inputs must produce identical
  patterns and cannot get both contradictory labels correct. Report
  fallback/recognition, confusion only observer-side permutation diagnostic,
  never used by router. Full paired learning curves, receipts, budgets,
  memory and costs. Sparse vs dense bitwise weight hashes at EVERY reward,
  equal actual deltas, and output hashes at every checkpoint/negative probe;
  blind exact vs global and blind trust vs global trust same parity. No
  claim of learned general context, speech, GPU, actual metabolic benefit.
* 5 pure unit tests and 4 native unit tests; upload early Wave48 evidence,
  retain historical regression coverage. Raise research-only CI timeout
  15->30 min after Wave47 historical workflow cancellation; no production
  workflow changes.

## Wave 49 — Self-Organizing Recurrent Context (research only)

* Wave48 replay is a development set: its two observed mixed-context failures
  motivated a positive-cone residual test. Six new seeds (4903, 4909, 4919,
  4921, 4931, 4937) are separate from the six known Wave48 seeds. Fixed
  thresholds are declared in LifePolicy before evaluation. No task context ID
  enters the controller. An independent, bounded atom committee accumulates
  recurrent-feature observations before admission; confirmed atoms can veto an
  earlier composite prototype when two separated endpoints explain it.
* Bounded lifecycle: confirmation, active routing, candidate expiry, exact
  duplicate merging, capacity-driven stale retirement, quarantine and
  reactivation. A monotonic generation UID owns the bank's exact weights;
  reused slots cannot inherit another UID's overlay. Archive expiry/eviction
  explicitly accounts for discarded payload. Active merges require equal
  actual weight bits and no incompatible stable teacher signature; do not
  average learned weights or assert equivalent future behavior.
* Geometry-only suppression can destroy a useful compound association.
  Hybrid policy permits reactivation if already delivered native credit
  contains repeated, stable and distinct target signatures for at least two
  cue keys against both endpoint atoms. No future teacher, oracle context
  assignments, or teacher during evaluation. Bounded teacher ledger is updated
  only after native learning. Compound admission is a tested heuristic, not
  a claim of general semantic compositionality.
* Exact adaptive row storage chooses sparse or dense based on array payload
  size. Hybrid vs dense must match actual working weights at each update,
  native deltas, lifecycle decisions, and detached evaluation output hashes.
  Byte counts are NumPy array payload only, not allocator overhead/peak RSS.
  Report lifecycle time, archive and signature costs separately.
* Five paired regimes (6 seeds each): known ambiguous replay, novel
  cold-start mixture (first eight observations mixed), novel ordered prefix
  through original random marker/recurrent targets, meaningful third
  compound context (three-bank capacity for every mode), and blind ablation.
  Compare Wave48, lifecycle without cone rejection, geometry-only lifecycle,
  teacher-aware hybrid and teacher-aware dense. Matching tapes and native
  credit caps; 150 runs, 15,840 episodes, detached held-out evaluation at
  five checkpoints and absent/mixed/unknown probes. Identical physical input
  cannot solve contradictory labels; these negative probes must match.
  Ordered prefixes share the source set, differ in temporal order and
  amplitude; cue rows still use controlled class opportunities. Episode
  boundaries remain imposed; no continuous spontaneous context segmentation,
  learned wiring, production trainer integration, speech/GPU or physical
  metabolic benefit claimed. Native source pin retained.
* Seven pure lifecycle/storage tests and three native tests; new evidence
  uploaded before historical regression audits. Report negative results and
  paired seed failures rather than optimizing on evaluation outcomes.

## Wave 50 — Autonomous Recurrent Neurogenesis (research only)

* Existing native REM sprouting and SWS pruning are unchanged. This experiment
  owns a disposable CPU B1 mesh via the pinned Wave46 native contract, with
  actual original integrate/learn and identical per-episode credit caps.
  A bounded sparse signed demand ledger records top observed pre-reward
  recurrent populations and credit only AFTER delivery/native learning.
  A fixed 12-episode nomination window freezes a source/target/victim/generation;
  the following 12 delivered episodes are reserved for causal validation.
  No context ID, hidden target label, held-out tape or future credit enters
  nomination. The class credit itself is supervised, not unsupervised growth.
* Birth in a vacant recurrent slot redistributes a bounded mass from its row;
  a full row competes via signed evidence and victim weight, preserving
  allocation and edge count. Strong rows and last live slots are protected.
  No duplicate live target, no extra neurons, no zonal target changes.
  The original native random recurrent graph is the starting topology.
  The actual private owner recurrent_targets and weights are changed only
  after settled reward, via exact row before/after hashes and generation
  compare-and-swap. Native router target/mask is rebuilt; unchanged signed/
  importance statistics are retained; changed-row eligibility and credit
  statistics are zeroed. No cross-generation history. New generation never
  decrements on the committed owner.
* Counterfactual effect is of the complete row edit, not an isolated synapse:
  identical later replay samples, two detached snapshots with only that row
  intervention, native forward only, signed delivered-credit utility and
  repeated-positive/worst-episode gates. No held-out selection. Exact
  rollback on detached after-image is checked bitwise; stale or learned-row
  exact rollback is rejected. No claim of live learned-weight rollback.
  Rejection leaves owner unchanged; subsequent competition may replace
  an earlier grown connection. Whole-graph causal discovery, cycles and
  neuron birth are not established by this one-contact protocol.
* Chemical availability is the mean actual local release gain (ATP/A1
  proxy). Token bucket credits based on that gate, both native replay arms
  charged per physical tick, accepted edit charged separately, capped
  balance/total probe ticks/edit count, rejected probes not refunded.
  Zero/low energy starvation must block edits; high-energy recovery allowed.
  These are explicit compute-work proxies, not actual ATP or speed savings.
* Five regimes: spare-slot birth, saturated row competition, teacher
  permutation halfway through, identical physical inputs with contradictory
  teachers, low-energy first half then recovery. Four arms: fixed native
  topology (same learn), randomized nomination from the same eligible
  list + causal gate, deterministic demand alone, deterministic demand +
  causal gate. Six new seeds (5003,5009,5011,5021,5023,5039), six cycles,
  24 delivered episodes/cycle, 120 runs / 17,280 training episodes.
  Independent detached input-jittered validation at start and each cycle;
  shifted task scored under old and new teachers, strict no-tie accuracy,
  signed margin and utility, identical blind outputs. Controlled identity
  sensory projection excludes direct output cue; no claims about production
  language, GPU, learned sensory wiring or spontaneous context boundaries.
  Report paired seed outcomes, cost, graph snapshots, generations, candidate
  rankings, all delivered activity/credit, rejected and accepted receipts.
* Six pure and three native tests; separate workflow runs Wave50 audit and
  uploads the raw JSON while historical ZANO regression remains unchanged.

## Wave 51 — Predictive Structural Intelligence (research only)

* Wave50 development audit: old actual benefit receipts motivated a
  conservative graph-support certificate (on these old six-seed traces it
  certifies 3,180 of the 10,068 causal replay ticks as unnecessary, with zero
  observed false-zero certificates). This is past-data development, not new
  generalization evidence. Use the same pinned CPU B1 native integrate/learn,
  original Wave50 generation-safe row edit and original native credit cap.
* Causal cone: union of before/after active recurrent support (identity
  retention included) and qualified positive zonal projection support.
  From independent zero-state episode starts, reachable support evolves
  via identity, recurrence and presented physical input. Differences can
  originate only when change-row source was reachable, propagate through
  the union graph and identity. Conservatively all targets of changed row
  included (including unchanged slots, FP32 accumulation order). If final
  possible difference misses all nonzero delivered credit coordinates,
  paired signed utility difference is exactly zero in this pinned native
  contract. Ignore suppressive chemistry and clipping in the support
  analysis (over-approximation); NOT an approximate near-zero threshold.
  No claim of identical whole-population output or traces when only credit
  support is excluded. No actual output values invented: null off/on
  values mean the pair was omitted with explicit proof of zero difference.
* Wave50 full vs exact screen compatibility arm: same nominations and
  logical reservations (do not reinvest saved probe tokens), same exact
  causal verdict and row transaction, same working graph hash, native
  post-normalization deltas, all observed activity and detached evaluation
  hashes. Audit requires every omitted pair to have equal actual utilities
  in full native baseline, every executed pair to match bitwise numeric
  values, and all 6-round decisions equal. Separately report actual native
  replay tick counts and logical token reservations; cone computation
  itself timed. Not a claim of overall wall-time or ATP reduction.
* Predictive opportunity auction: frozen top-eight Wave50 candidates,
  first-hop row-weight-delta / signed-credit estimate from actual previously
  delivered pre-reward source activity. Ignore nonlinear later interactions
  in this estimate; NEVER use it as acceptance authority. Estimate paired
  verification work using same support certificate on prior observations;
  rank by nonnegative estimated gain per expected sample work. Two bounded
  kind-specific calibration ratios updated only from full exact subsequently
  measured causal verdicts. Auction reserves actual probe ticks, can
  reinvest physical savings, retains all original causal gate rules.
* Protected arm: bounded 16-key archive, one past positive-utility delivered
  example per observable first-pulse support fingerprint (including
  simultaneous physically distinct markers), no hidden task IDs. Archive
  is updated only after native delivery. During a proposed edit separately
  replay old examples with IDs <= nomination cutoff whose physical key is
  absent from current later validation. Exact screened old-pair zero
  certificate also allowed. Veto if currently useful old association loses
  >.012 signed utility, or if protected probe cost cannot be reserved.
  Identical cue keys in current validation supersede archived examples;
  contradictory teachers for identical input cannot both be preserved by
  one global graph. This is a limited physical cue fingerprint rather
  than Wave49 autonomous recurrent context routing. Native weight learning
  itself may still forget; no claim of general continual-learning guarantee.
* 30 development fixtures (six known seeds, five Wave50 regimes), full
  vs exact-screen. 42 new fixtures (5101,5107,5113,5119,5147,5153; seven
  regimes), four arms: full Wave50, exact-screen, predictive auction,
  predictive auction with retention. Additional staged distinct cues and
  physically marked contextual switch use native random recurrent targets;
  independent waveform jitter for evaluation. In contextual switch the
  marker is an actual simultaneous input, not an external routing label.
  228 runs, 32,832 delivered training episodes across six cycles; 72 exact
  baseline/screen pairs, held-out old/new curves, individual seed deltas.
  Archive/proof/forecast/veto receipts, input tapes, row before/after,
  generations, budgets and timing saved. Blind paired identical outputs
  remain equal. All threshold choices fixed before fresh-seed audit.
* Six pure and three native tests, one small parity smoke, separate CPU
  workflow; full historical audit continues. No production trainer/core
  changes; no new neurons, context-specific topology banks, joint
  multi-contact motif transactions, GPU, speech or biological ATP claims.

## Wave 52 — Contextual Topological Engrams (research only)

* Wave49 immutable UID lifecycle meets Wave50 recurrent contact growth and
  Wave51 exact causal screening. A fixed common native prefix encoder
  produces an actual recurrent activity vector at a silent boundary.
  Route without observer IDs or teacher data; retain that physical state
  while switching a single native owner's graph/weight/generation/signed
  credit/importance image. Reset traces/router history at the boundary;
  normal capped native suffix credit settlement. Fixed shared sensory
  projection and no learned common-base consolidation.
* Sparse absolute-row overlays: exact immutable content-deduplicated row
  pool with collision checks, reference counts and independent copies.
  Dense comparator holds independent images. UID quarantine and reactivation
  restore all five fields; expiration/eviction removes graph and scheduler
  state. Active merges prohibited (graph equality alone cannot qualify
  scheduler equivalence). Report numeric payload + portable 36-byte index
  per retained overlay reference, not Python peak RSS or total runtime memory.
* Per-UID nomination window, separate later causal validation window;
  one shared physical replay token/edit budget across UIDs. Donor references
  can prioritize a contact only after its independent local nomination.
  No donor weights, credit or installed links copied. Same native causal
  validation, generation increment, row-credit invalidation, rollback.
  Zero-effect certificates start from actual nonzero common prefix state.
  Dense audit physically replays both arms of every certified-zero pair,
  asserts exact utility equality, accounts audit-only ticks separately.
  No reinvestment of dense control work into decisions.
* Four matched modes: global growth, fixed topology with context-specific
  weights/credit, sparse context topology, dense context topology. Six
  prospective seeds (5209/5211/5227/5231/5233/5237), six regimes (sequential
  contradictory switch, interleaved, cold mixture, ordered prefix with
  identical marker source set, partially shared teachers with initial
  recurrent vacancies, physically absent marker). Native random recurrent
  initial contacts; common sensory identity projection for a controlled
  experiment, not production topology. 192 delivered trials per run,
  144 runs/27,648 planned trials; independent waveform-jittered paired
  held-out tests at 0/48/96/144/192 and physically identical no-marker
  negative pairs. For conflicting teachers both answers must be correct
  for paired success; identical physical negative arms must be bitwise
  equal. All seeds, policies and thresholds fixed before full audit.
* Store/route/graph/credit receipts, separate causal replay IDs, observed
  boundary activity, budgets, generation edits, per-seed metrics, timing
  and raw input tapes saved. Sparse/dense exact per-episode parity, five
  checkpoints plus negative hash parity. Pure/native unit tests, smoke and
  dedicated CPU Actions workflow; no changes to main, trainer, core, speech,
  new neuron count or biological claims. This is a controlled-prefix
  laboratory test, not a fully autonomous speech context boundary detector.

## Wave 53 — Adaptive Connectome Consolidation (research only)

* Wave52's row overlays were effective relative to dense images, but no
  cross-bank whole-row deduplication occurred in the native cohort. Split
  structural identity (target + generation) from weight, signed credit
  and importance into four independent immutable exact component pools.
  Reconstruct all five native fields bitwise; no shared mutable learner
  state, averaging, or change to frozen prefix. UID quarantine and expiry
  inherit Wave52. Report portable numeric/index payload; compare also
  against Wave52 normalized to compact uint32 row/uint32 pool index
  (8 bytes/reference rather than 36). Factorized portable index: uint32
  row, uint8 group mask, uint32 ID per changed component; actual binary
  payload length checked, outer metadata and Python allocation excluded.
* Causal motif consensus: a (source,target) direction must have >=2 distinct
  other active UID witnesses, each from an actually accepted native
  intervention with generation, nomination cutoff, later validation
  episode ID and gain, and each still occupying the matching current
  positive contact. Bounded registry; replaced/expired and quarantined
  witnesses cannot count incorrectly. Registry cost reported separately.
  Reuse only prioritizes a locally nominated candidate after 4 instead of
  8 delivered observations, max 3 fast attempts per UID. No initial graft,
  donor weight/credit copy, reduced energy charges or unconditional
  admission. Separate later 4-episode native off/on causal verification
  with original gain, harm veto, generation, cap and rollback contract.
  Recheck donor consensus before validation; if lost, abandon fast attempt.
  This is shared structural storage plus a causal structural prior, not
  execution of a consolidated common learned graph.
* Four paired arms: unmodified Wave52 scheduling/storage, exact factorized
  storage with unchanged scheduling (bitwise parity required), unconditional
  rapid 4+4 growth (short-window control), and consensus-gated adaptive
  4+4/8+8. All use one private native mesh, same physical tape and native
  credit policy, same global edit/probe energy limits. Fresh six seeds
  5303/5309/5311/5323/5333/5347; five regimes (reuse, partial, conflict,
  ordered identical marker set, blind absent marker). Two 96-trial donor
  stages with shared teacher associations but different physical prefix
  context; one 96-trial previously unseen recipient stage with same,
  partially shared or contradictory associations. Random native recurrent
  targets with one vacant slot, deliberately controlled sensory identity
  encoder. 120 runs/34,560 planned training episodes. No teacher IDs
  enter routing, selection or consolidation. Ten held-out checkpoints
  including recipient at +8/+16/+32/+48/+96, three same-waveform context
  evaluations per cue, physically identical no-marker negative triplets.
* Per-episode graph/credit/route receipts, live motif witnesses, fast
  nomination and later validation IDs, budget, component payload, activity
  and checkpoint hashes, seed-specific deltas and actual timing saved.
  Exact baseline/factorized parity, not a quality assumption for adaptive
  mode. Prioritization tested against unconditional short window; no
  claim of universal transfer, speedup, speech or production GPU value.
  Four pure and three native tests, smoke and full dedicated CPU workflow.
  No modification to main, core, trainer or Wave52 implementation.

## Wave 54 — Evidence-Adaptive Structural Plasticity (research only)

* Wave53's 22 early consensus candidates never passed 4-sample causal
  validation: 20 had no positive target-credit observation and two had
  only one. Retrospective opportunity coverage (not causal proof) reached
  two positive target-credit episodes by 12 observations in all 22
  cases. Fix the acquisition schedule, not the intervention threshold.
* Bounded sequential coverage gate: nominate after usual 8 delivered
  episodes, or after 4 only for an independently locally nominated
  candidate with two currently live, causally validated donor UIDs.
  Accumulate consecutive distinct later samples in that UID: minimum
  4, maximum 16. An opportunity is delivered positive credit on the
  nominated target AND actual presynaptic peak >= existing source floor.
  Require the unchanged min_positive count (2). This is a conservative
  heuristic for sufficient exposure, not a causal or statistical proof.
  Upon coverage, perform exactly one original native matched on/off
  validation over the ENTIRE accumulated tape, including negative and
  irrelevant observations, at current weights with original budget,
  worst-harm veto and repeated-gain threshold. No peeking at replay
  outcomes during stopping, no selective replay, no new edits on
  timeout or expired consensus. Timeout spends zero replay ticks.
  Empty nomination preserves original fixed cadence. Pending window
  remains UID-local and is removed with expired/evicted archive.
* Direct generation-aware contact reads use the existing factorized
  absolute row/component map (structural and weight groups plus fixed
  base) instead of materializing a complete bank per donor. No new
  mutable graph cache, no additional numeric index storage. Exact
  fixed-reference/indexed per-episode structural, graph, native receipt,
  motif and held-out hash parity required. Actual lookup count and wall
  timing reported; no peak RSS or production speedup claim.
* Five paired arms: exact Wave53 factorized fixed reference, indexed
  fixed, Wave53 early fixed 4+4 (using exact indexed registry), coverage
  only with normal nomination, and consensus-guided early coverage.
  Four fresh seeds 5407/5413/5419/5431 with reuse, partial reuse,
  contradictory recipient and rare/imbalanced recipient (4/2/1/1 cues
  per 8 episodes); one same-seed blind absent-context negative control.
  Native random recurrent topology with one vacant slot per source,
  controlled sensory identity projection. 85 runs/24,480 scheduled
  training episodes; two 96-episode donors and 96-episode recipient,
  eight independent paired held-out checkpoints and blind triplets.
  All arms share physical tapes, same native energy/probe/edit caps and
  frozen prefix; no teacher IDs or future observations in routing,
  scheduling, or growth. No new assumptions about speech, autonomous
  context boundary detection, biological accuracy or GPU scaling.
* Record each terminal coverage decision, retained observation IDs,
  target credit and source peak, full replay and veto receipts, budget,
  active/pending UID, direct lookup count, timing and native behavior.
  Three pure and three native tests, smoke and dedicated CPU Actions
  workflow; all changes research-only, no main/core/trainer changes.

## Wave 55 — Predictive Structural Arbitration (research only)

* Wave54 established normal coverage-only over fixed/early scheduling on
  controlled recurrent associations. Wave55 explicitly predicts future
  internal exposure, minted budget tokens and suffix duration, not token
  language logits or subjective state. Antecedent UID observations only;
  no labels, replay outcomes, speculative edits or future inputs.
* For every admitted UID retain a 24-episode rolling history of actual
  presynaptic threshold and positive credit **joint** bitsets plus mint
  counts, suffix lengths and episode IDs. Per sample normalized payload
  2*ceil(N/8)+10 bytes. UID histories removed on expiry/eviction; no
  cross-UID credit. Each next-state prediction is issued before observing
  that episode, and compared to a global rolling prior on the same tape.
* At cutoff count actual joint exposures, Beta(1,3) fixed cold-start
  prior, posterior predictive Beta-binomial tail for the unchanged
  minimum two opportunities within horizons 4/8/16. Expected bounded
  wait uses sum of survival probabilities; estimate nominal pair ticks,
  replenishment, token-cap headroom, remaining native probe allowance.
  Forecasts assume exchangeability within recent history; changes in
  rhythm can invalidate them. No claim of calibrated probabilities.
* Rank only already-local signed DemandLedger nominations; forecast
  affordability and probability per expected nominal tick, modest donor
  prior. Standard nomination is not vetoed by prediction. Bounded waiting
  age gives repeatedly bypassed still eligible candidates priority after
  two misses; vanished/invalid candidates cannot be resurrected. At
  early 4 only existing two-live-donor consensus is eligible; require
  predicted coverage by 8 >= .75, >=4 prior observations including
  cutoff, and estimated affordable. Otherwise use usual 8. This does
  not increase structural or energy caps. Complete later consecutive
  Wave54 tape, timeout, exact native on/off replay, repeat benefit,
  harm veto and transactional rollback unchanged. Nominal forecast
  not actual replay cost; causal-cone screening remains native.
* Five paired arms: unmodified Wave54 coverage, shadow with exact
  per-episode physical and evaluation parity, Wave54 early consensus
  coverage, predictive ranking only, and rank plus early gate.
  Four fresh seeds 5501/5503/5519/5521; reuse/partial/conflict/rare
  and joint opportunity-frequency, chemistry/tempo shift (recipient
  alternating 24-episode blocks), plus one blind negative fixture.
  105 runs, 30,240 scheduled training episodes, eight checkpoints and
  negative triplets; same tapes in every arm. Energy/tempo regime flags
  observer-only, not provided to controller. Shadow prequential
  prediction success is distinct from downstream adaptation success.
* Record all forecast candidates, cutoff, prior history/counts, chance,
  estimated nominal cost and headroom, ranking and age, triggered or
  deferred decisions, one-step mint/duration absolute errors, terminal
  coverage Brier scores vs fixed Beta prior, expected span/cost errors
  (resolved windows only; unfinished windows right-censored), actual
  replay, budget, state hashes and held-out accuracy. No GPU/speech/
  biological ATP or general performance claim. Five pure, two native
  tests and dedicated native CPU workflow. Research branch only.

## Wave 56 — Predictive Interoceptive Dynamics (research only)

* Wave55 forecasts were useful relative to a fixed prior, but stationary
  prediction was weak for individual opportunities and abrupt minted-budget
  shifts; unconditional candidate reranking had adverse quality/cost. Keep
  Wave54 ordinary signed donor ranking, and isolate forecasting from action.
* Joint source/credit bitset history unchanged. Age-conditioned renewal
  hazard in bins 0..6 since last opportunity, unknown left-censored age
  ignored for conditional counts; shrink each bin by four pseudo-observations
  to past stationary mean. Propagate probability over age x opportunity
  count for a finite horizon, absorbing at the unchanged required count.
  Probability by 4/8/16 and expected capped span; no Monte Carlo or
  future observations; exchangeability replaced by a simplified renewal
  hypothesis, not a calibrated or biological model.
* Four observed state channels per admitted UID: actual minted token proxy,
  suffix ticks, fraction of presynaptic active populations, final mean
  population activity. Last/short-3/long-24 predictors compared by
  prequential discounted absolute error (decay .8). Discrete minted jump
  >=2 resets its own history; noisy channels reset after two same-direction
  residuals beyond their channel threshold, then 3-observation unsettled
  period. Reset only predictive state, never graph, physical chemistry,
  credit or normal growth ledger. Actual samples remain in the original
  causal coverage tape. No future, target labels, or causal outcome in state
  learning; these are scalar proxies, not full chemical trajectory or
  language prediction.
* Compare renewal, stationary and repriced stationary forecast on the same
  candidate, using actual terminal coverage including timeout. Estimate
  nominal paired cost using predicted future mint/ticks; screening and
  true budget remain original. Keep 24 matched prior horizon-8 Brier
  losses per UID and global diagnostic calibration; empirical event-rate
  prior also issued before outcome. Trust only if >=6 resolved reports
  and selected candidate-specific model beats empirical base by .005,
  local when mature, global calibration (not other-UID credit) otherwise.
  Confidence version blocks early checking during minted/timing transient.
* New active modes only use forecast to allow early check at 4 when two
  current live donor witnesses and signed local candidate already qualify,
  forecast p8 >= .75 and predicted nominal cost affordable. First eligible
  inherited ranking; ordinary nomination at 8 absolutely unchanged.
  No edit without distinct actual later covered tape and original paired
  native replay, repeated gain, harm veto, unchanged budget and rollback.
* Five paired arms: unmodified Wave54 coverage, exact-state interoception
  shadow, Wave55 full predictive arbitration, Wave56 ungated renewal
  early forecast, Wave56 confidence-gated early forecast. Three fresh
  seeds 5603/5611/5639, reuse/conflict/rare/shift/decoupled recipient
  regimes, one blind negative fixture. Shift couples frequency, chemistry,
  tempo; decoupled alternates chemistry every 16 and tempo every 24
  with balanced cue tape. Eight balanced checkpoints and negative
  triplets. 80 runs / 23,040 scheduled native training episodes. Observer
  regime and context labels never enter controller.
* Compare every one-step channel predictor to unreset24 and last-value
  baselines, candidate forecast to same-tape stationary, empirical
  prior, always-positive; timing and normalized retained numeric payload
  (not RSS); resolved-window coverage Brier and span/cost MAE, censor
  unfinished windows. Record each confidence/deferral receipt plus
  native graph hashes and actual replay. Five pure and three native tests,
  smoke + full dedicated CPU workflow. No main/core/trainer changes,
  GPU/speech claim, biological ATP or general performance claim.

## Wave 57 — Counterfactual Interoceptive Control (research only)

* Wave56 renewal early improved final recipient accuracy on its matched
  fixtures, but the strict reliability arm admitted no early intervention.
  Wave57 compares the prospective consequences of two feasible *timing*
  actions rather than imposing another global confidence veto. Candidate
  selection preserves the first Wave56 eligible candidate, or the first
  live-consensus, locally supported candidate with adequate history if
  Wave56 has none. Ordinary signed nomination at count=8 is unchanged.
* Exact first-passage PMF over hazard age x capped opportunity count.
  Compare nominate now (at count=4) vs delay four delivered UID episodes.
  During delay age evolves; opportunities cannot count toward validation.
  Mandatory minimum=4, maximum=16, repeated opportunity count unchanged.
  Both forecasts assume the same candidate remains viable and fixed state
  scenario, not an actual counterfactual gain or full state trajectory.
* Integrate capped token balance, nominal paired work, remaining probe
  and edit caps and conditional acceptance prior at each stopping time.
  Timeout and unfunded outcomes do not spend. Rejected probes still cost
  work; accepted probes additionally charge edit cost. Forecast terminal
  and common-horizon reserve, risk, acceptance, and timing-weighted score
  minus normalized work and reserve deficit. No tokens minted from forecast,
  no hypothetical credit, no edit permission. Actual paired native trace
  and harm veto always authoritative. Future inter-UID spending, candidate
  changes and causal-cone savings may differ from model assumptions.
* Descriptive Beta(2,2) prior of real verdicts, rolling 24, per UID when
  >=4 settled verdicts else global (rates only, no credit transfer).
  No timeout, budget veto or untested counterfactual treated as a verdict.
  Nominal variant uses central Wave56 state and renewal hazard; robust
  variant averages central (weight .5) plus recent 12 observed JOINT
  mint/tick pairs under renewal and stationary hazards (.25 each), and
  subtracts .25 of the mean-to-worst advantage gap. Fixed policy: minimum
  funded probability .50, score advantage .015, work weight .18, reserve
  floor .20 cap, reserve weight .20. These are research hyperparameters.
* Per-action first-cycle actual receipt at next validation, including
  whether wait led to a different candidate, paid verdict, cost, remaining
  tokens and realized score; unfinished/evicted windows censored. Forecast
  metrics matched by issued choice and same-candidate subset; no online
  training on hypothetical or alternate-arm outcome.
* Six prospective modes: Wave54 coverage, Wave55 predictive_full, Wave56
  renewal_early, Wave57 control_shadow (physical parity with Wave56),
  control_nominal, control_robust. New seeds 5701/5711/5737, reuse,
  conflict, rare, coupled shift, decoupled shift, additional pressure
  (scarce mint/high tempo-cost intervals), blind negative. 114 full runs,
  32,832 primary training episodes, eight checkpoints and blind negative.
  Additionally, at the FIRST candidate-bearing shadow choice per fixture,
  re-run the identical prefix (verify every physical receipt), force only
  opposite timing in a separate audit-only subclass and continue original
  timing. Compare actual first-cycle outcome and final held-out evaluation
  on exact matched tape; both arms can select different ordinary contact.
  Fork outcome never enters online model. Record all fork tails and prefix
  hashes, no exclusion by observed result. Dedicated smoke and full CPU CI;
  six pure and three native tests. No production/core/trainer/GPU/speech
  claim; retained payload and work are proxies, not biological ATP or RSS.
