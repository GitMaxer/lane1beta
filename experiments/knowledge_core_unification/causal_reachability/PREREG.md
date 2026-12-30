# RFC-23 preregistered threshold/reachability experiment

Base multidimensional e6b2d20d6ff68846b574e15449f482e994f4e1d4.
RFC22 actual native artifact 18198691480, SHA256
730787cf5279f84ad4d0097fb73fb41b31f6c7dadbb768c1c800dd9029d555fe:
144 arms, 432 ticks, rank zero; all 32 signed probes and 24 external
references changed exported end hash, zero changed Mesh. No candidate
authorized. RFC23 is independent research on current base, not an overwrite
or retrospective threshold adjustment for RFC22.

Actual CPU disposable MoE: two columns x 32 neurons, eight afferents,
RFC22 engineered weights/c_m/stochastic settings, two warmup ticks with
seed-specific inputs. Six observed ticks per matched arm; first five
form the observed trajectory; last tick protected fixed input [0.75,0,...].
Initial owner/RNG and ticks identical per comparison; exact all-channel OFF
repeat, exact exported runtime + Python/NumPy/Torch RNG restore after every
arm. Capture actual frame.router_input, zone_weights, zone_afferents,
spikes_by_zone, mesh_activity, mesh_final_source, and read post-step
pyramidal somatic/basal/apical voltage, adaptive threshold, refractory state, last feedforward current and energy from the disposable owner.
These are native local traces, not whole-organism ATP or proof of a
particular causal edge. No direct state/weight writes in intervention arms.

Independently seeded FIT [2301,2303,2307,2311]; CAL [2321,2323,2327,2333];
HOLD [2341,2347,2351,2357]. Base inputs first five uniformly [0.35,0.55],
sixth protected. All allowed pulses preserve [0,1] inputs. Dose is input
L2 amplitude (.12,.30,.60) and dwell (1,3) on four orthonormal Walsh
directions, each with +/- sign: 48 fixed programs per FIT owner.
Two additional diagnostic controls: +/- coordinate .12, single tick for
each of four axes (8), and contrast input [0.75,0,0,0,...] vs OFF at first
tick only (outside candidate family; diagnostic only). All arms six ticks.
Reference A: .48*[.5,.5,.5,-.5], B: .48*[.5,-.5,-.5,-.5], each dwell 2.
Reference pulses are evaluator-only off-grid tasks, not acquired semantics.
No fit to CAL/HOLD, no tuning threshold from outcomes, no automatic expansion
of dose or duration. If FIT has no qualified candidate, run CAL/HOLD
reference and sham controls with OFF candidate, report refusal.

Layer-distance threshold fixed: router/gates/afferents 1e-7 max absolute,
somatic/basal/apical voltage and threshold 1e-5, last feedforward current 1e-6, energy 1e-7, spikes / refractory / winner category exact,
mesh 1e-6. First observed change time and maximum difference at each
layer; Mesh threshold atlas is the minimum tested cost among positive
probes, not exact physiological threshold. No causal layer attribution
from correlations in observed changes. Cost = sum squared input
perturbations over tick schedule = dose^2*dwell; not measured ATP.
Report energy deficit and spike counts separately.

FIT selection: reference contrast RMSE >1e-6 for all four seeds, at least
three seeds have candidate Mesh change >1e-6, candidate mean relative
target error <= .90 of OFF (each per-owner error normalized to OFF
reference error), no per-owner harm vs OFF, <= .95 of equal-cost
opposite-sign sham, maximum last-tick Mesh RMS drift <=.10 and mean
local energy deficit <=.05 per owner. Select lowest input cost, then
lowest mean relative error, then lexicographic program identifier.
Freeze two task programs (or None). On CAL and HOLD independently,
same criteria plus candidate <=.95*same-cost wrong-task direction
(other role's signed direction at current dose/dwell), distinct selected
directions, nonzero distinct reference trajectories for both tasks.
Require independent exact initial anchor hashes and nonreplayed OFF
mesh and reference trajectories across FIT/CAL/HOLD; canonical float64
max-absolute near tolerance <=1e-8, report shared starting frames
separately. Admission requires both CAL and HOLD, independent physics,
FIT qualification. Neither failure nor success authorizes runtime
promotion. Inputs/observations capped. Checkpoint hash binds frozen
policy and full evidence tape, detached research only.

Positive/negative synthetic plants are mechanical test controls only.
If the native fixture is insensitive, report scientifically valid
NO-GO even when CI integrity passes. Do not claim speech, learned source
lineage, full chemical ownership or G3 behavior.
