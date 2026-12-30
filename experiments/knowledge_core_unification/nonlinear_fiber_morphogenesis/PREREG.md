# RFC26 — Nonlinear Causal Fiber Morphogenesis & Threshold-Adaptive Semantic Geometry
Frozen prospective research experiment on multidimensional e6b2d20d6ff68846b574e15449f482e994f4e1d4, stacked on RFC25
d6b77d4054e3380777bf0e4bde9e57c589dc1e43 (PR #95, not merged).
RFC25: 33/36 rank-four charts, only 2/36 mixed validations, 1/24 role gate, 0/12 paired gates.
A single post-hoc curvature residual failed to generalize. Hypothesis: measured local event chambers and budgeted edge
refinement improve interpolation and actuation, without relying on a derivative of hard spiking dynamics.

## Native, not surrogate
Same integrated Flat Night Lab tiny fixture as RFC25: native chemistry/thalamus/TRN/Cortex/Mesh, 3x128 neurons, 64 input,
4 engineered afferent axes, 6 physical ticks, target 1–4, protection 5–6; same L1 cap .36. Stand-in exact codec and
explicit role annotation, no speech/BPE or actual language inference claim. Fresh independent seeds DEV 2657,2663;
HOLD 2671,2677,2683; two new scenes/owner (4,5 vs 6,7), distinct contextual compositions but vocabulary reused.
One owner snapshot per scene, no learning or dialogue writes, exact exported runtime/RNG restoration on every arm.
Retain native comparator summary at each current active zone: finite, raw supra-threshold, refractory-blocked,
metabolic-blocked and emitted counts; validate emitted counts against actual spikes. Capture native near-threshold
fraction and mean effective threshold-pre-reset soma gap from telemetry. Inactive zeros explicitly masked; threshold
evidence is after running a measured calibration node, never an oracle at a future query. No mutation to native
threshold update, chemistry, or connectome. Native snapshot digest checked at restoration; reuse verified restored
digest instead of exporting the identical snapshot twice.

## Frozen comparison
Each phase 1/2/3: common OFF, 8 signed full axis probes and 8 half-dose axis probes. Adaptive and fixed each add
6 probes, total 23 measured nodes per model including common OFF. Fixed six deterministic mixed two-axis midpoints.
Adaptive chooses 6 successive novel midpoints between measured endpoints, using novelty times (.25 + capped event
disagreement / .045). Event disagreement .5*spike Hamming + .3*final-source Hamming + .2*mean comparator/near/gap
distance, calculated on phase..target-window end. Event radius .045 fixed based on RFC25 categorical scale, not RFC26.
Novelty floor .025 of action L1 cap, no validator query in calibration. Both arms physically executed even if repeated.
Retain selected parents, measured child midpoint residual, and endpoint and child event distances.
Local chart is pivot-nearest input node and up to 5 neighbors mutually compatible by measured event radius; choose
convex weights by regularized Frank-Wolfe input reconstruction; no role target in construction. Input support
requires >=2 effective weights (unless exact measured node), L1 reconstruction error <=.30 cap, nearest distance <=.70 cap.
Count graph components only as a diagnostic, not semantic dimensions. Unseen state event identity is estimated by
local proximity, not assumed physically guaranteed. Fixed ungated model identical measurements/solver with no
event compatibility; RFC25 signed linear-ray diagnostic uses fewer calibration probes and the shared candidate set.
Two independent fixed off-grid mixed validation arms per phase, not used to refine, fit, or select basis.
Candidate set 128 target-blind novel rational four-axis mixed actions per phase, excludes union of all calibration
and validation neighborhoods within .025 cap. Same catalogue for all 4 models. After charts + validations built,
measure distinct source-derived reference targets at predeclared phase, inverse selects candidate minimizing model
relative response residual, prioritizing locally qualified candidate. No target action/phase supplied to inverse.
Model permit: independent nonnull validation residual <=.50 and input support, within .35 cap of planned action,
compatible measured pivot (event model), planned support and predicted relative E<=.40. Linear/ungated obey same
validation proximity and no extra event restriction. If no qualifying candidate, run best predicted shadow arm
and explicitly record abstention; not production actuation. Known-reference forward prediction is a separate
diagnostic, not used by inverse or certificate. All four modes get native own-role arms, same L1 cap, unequal
realized L2 dose possible; adaptive/fixed also exact repeat/own-phase equal-L2 wrong-role swaps.
Full individual role gate identical RFC25 thresholds: model permit, nonnull, exact repeat, realized relative
E<=.50, wrong minus own E>=.15, equal L2, protected Mesh RMS<=.10, ATP deficit mean<=.05. Both references
distinct by .15 relative effect, both roles pass before paired gate. Only >=2 independent HOLD owners of same
source with full adaptive pairs allow non-authoritative shadow index (source root/receipt/cell pins).
No native write, no new physical neuron dimensions. “Morphogenesis” is measured refinement of research chart
nodes, not arbitrary birth of native neurons. New source states locally calibrated; no zero-shot transfer.

Primary research advantage on HOLD: >=10% reduction in validation weighted residual AND mean realized relative
E versus fixed event model, mean input L2 squared cost <=105% fixed, no fewer qualified roles. This test is
separate from semantic gate and not an energy consumption benchmark. Do not optimize after seeing HOLD or
relax thresholds. Report all four modes, local checks and negative results. No promotion always.

## Reproduce
From repository root, pinned CPU torch 2.6.0, numpy 2.3.5, `pip install -e '.[dev]'`.
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
python -m unittest discover -s experiments/knowledge_core_unification/nonlinear_fiber_morphogenesis -v
python experiments/knowledge_core_unification/nonlinear_fiber_morphogenesis/native26.py --out rfc26-native.json
```
