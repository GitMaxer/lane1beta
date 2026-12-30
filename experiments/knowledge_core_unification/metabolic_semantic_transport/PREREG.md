# ZANO RFC-27 — Metabolic Semantic Fiber Transport & Event-Calibrated Nonlinear Operators

## Preregistered scope, 2026-12-30
Stacked on RFC26-S1 frozen f24b55e4510d9dfac5c1a6a1610ee27e25b076a9,
PR #99, ultimate target multidimensional. Research experiment only, native
integrated Flat engineered CPU plant (3 x 128 neurons, 64 input, four axes,
six physical ticks), explicit stand-in codec/role annotations. No production
state, weights, memory, or chemistry writes; native snapshot restore in the
fixture. No claim of natural language understanding, G3, GPU, joules or
online adaptation of autonomous chemistry.

RFC26 evidence: all 72 same-input factorial effects changed under each
nonbaseline chemistry manipulation; 72/72 factorial interactions nonzero.
Condition-matched improvement exceeded 10% in both forward & inverse
errors, but matched/stale squared input dose ratios 1.36, 2.39, 1.93 failed
the 1.05 threshold. Hard event gating showed no robust advantage. Weak
reference effect inflated mean relative residual. RFC27 addresses these
specific failures rather than silently relaxing prior gates.

## Hypothesis
A stable address A = SHA256(source witness, explicit role, bound codec token)
identifies a fiber; its response geometry, not A, changes with the measured
initial ATP/Ado state and physical threshold events. This is a finite
source-indexed causal response hypothesis, not proof of autonomous knowledge.
The native target is an OFF-subtracted, same-tick Mesh contribution grounded
in final source categories and measured in that chemical condition.

Calibrate four corner charts, at normalized (a,b) = (0,0),(1,0),(0,1),(1,1),
where ATP multiplier = 1-.15a, Ado increment=.12b. States are controlled
digital interventions, not biological doses. Masked complete export SHA must
be identical, excluding ONLY zone_atp and zone_ado. Every arm restores its
exact state, owner, source, tick and full native snapshot hash.
Interior held conditions: mid=(.5,.5), asym=(.75,.25). No extrapolation.
These coordinates are known intervention labels, not autonomously inferred
metabolic state. Each interior anchor gets six sparse non-OFF paired probes,
plus OFF and exact repeat. Each corner gets 22 non-OFF probes plus OFF and
repeat, same coordinates. Corner training is amortizable only as a hypothesis;
the total initial acquisition cost is reported, not called cheaper than
an individual local full chart.

Frozen DEV owner 2711; HOLD owners 2713,2719,2729; common explicit scene7
gamma shows beta, same source and role token identity (not a fresh vocabulary).
Only phase 2 is tested, at six ticks per arm. Outcomes reported for DEV
and untouched HOLD separately; no parameters tuned between them.

## Operator
For each corner k: signed-ray linear backbone L_k(u) with anchored Gaussian
kernel ridge residual R_k(u), K0(u,v)=K(u,v)-K(u,0)K(0,v).
Sigma .36 in action/BUDGET coordinates, ridge .01. F_k(0)=0.
Bilinear weights b_k(a,b) implement state interpolation. For each sparse
paired probe j, measure event distance d_jk between the native target
and corner tapes: existing RFC26 spike/source/comparator metric.
At unknown u, interpolate these measured distances with Gaussian
action-space weights p_j(u) (same sigma), then
  w_k(u,s) = b_k(s) [ .15 + .85 exp(-sum_j p_j(u)d_jk/.06) ] / Z.
No event oracle at query; no hard deletion of a corner; no geometry
extrapolation. Estimate F_prior=sum_k w_k F_k. Correct using a new
anchored kernel residual on the six measured target-state residuals.
Event weights do not themselves certify causality.

Modes: stale base F_0; bilinear no target residual; sparse_local (six target
probes alone); transport (bilinear + six residual probes); event_transport
(soft event weighting + same six residual probes). The last two share
ALL calibration arms; event benefit must beat this budget-matched ablation.
Four corners and both target probe sets are fit before held validations or
references. Two independently fixed mixed validators per target state do not
enter weights/fitting. Their residual and action proximity only qualify a
proposal. Reference action directions are preexisting source-vector directions,
renormalized to L2=.18. Both role targets measured after fitting.

## Equal-dose inverse
Target-blind catalogue of all 384 signed permutations of (1,2,3,4)*.18/sqrt(30),
with novel distance floor .025 (normalized L1) from probes/validators.
All actions have squared L2=.0324 (tolerance 1e-14), L1<=.36, same phase.
All models select by minimum predicted absolute RMS error, tie by catalogue
order. Reference action is never passed to planner; exact equality forbidden.
Execute every selected proposal only inside research fixture, twice, including
weak/unpermitted targets. Wrong-role control is the other role's actual
same-phase, same-dose arm; no synthetic predicted counterfactual. If both
plans select the same action, role contrast fails.
All error summaries retain all absolute errors, including weak targets.
Predeclared detectable target RMS floor .001 (engineering floor, not a
measured statistical limit). Weak targets cannot qualify; report their count,
all-target weighted error, and detectable-only diagnostics. Local certificate:
valid >=.001 target, relative validator error <=.5 and normalized L1 distance
<=.35 from candidate. Per-role gate: pred relative <=.4, actual <=.5, wrong
minus own relative >=.15, exact repeat, protected mesh <=.10, ATP deficit <=.05.
Pair gate requires both roles and separation >=.15*max norm.
No production promotion even if every research gate passes.

Research comparison vs stale and vs equal-probe transport independently:
at least 10% reduction in each of validation weighted RMS, physical weighted
RMS over all targets, and physical weighted RMS on detectable targets;
>= half HOLD roles detectable, no fewer role gates, exact all repeats,
equal dose and mean native ATP deficit no more than comparator +.001.
No threshold tuning after native result. Sparse local/bilinear are diagnostic.
Shadow-only evidence requires two independent held owner roots with event
pair gates in BOTH interior states. No later promotion is authorized.

## Reproduction
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
python -m unittest discover -s experiments/knowledge_core_unification/metabolic_semantic_transport -v
python experiments/knowledge_core_unification/metabolic_semantic_transport/native27.py --out rfc27-native.json
```
Python 3.12, numpy==2.3.5, torch CPU==2.6.0 and repository dev dependencies.
Expected 4*24 + 2*32 = 160 arms / owner; total 640 arms, 3840 native ticks.
Raw and verified JSON artifacts; verify() independently reconstructs input
from source and seed, checks exact plans and full tape bindings, reconstructs
selection, outcomes and all decision logic without native rerun. Synthetic
contract tests not counted as native evidence.
