# ATP and ADO: distinguish the physiology owner from its native Mesh consumers

**Detached CPU qualification, source pin `4aa429014f4a06ddc96b5140081389e98d477b6b`. No runtime changes, learning, default activation, GPU, private checkpoint, or hardware.** This addresses the P1 causal-identifiability hypothesis in [research notes 96ea463](https://github.com/GitMaxer/lane1beta/blob/96ea46350af03c21fe1544a76a5e9bbe133f243f/reports/research/web_research_20261228_1h/NOTES.md), not the separate #28 ATP settlement engineering proposal.

## 1. Native source and hypothesis

[OrganismPhysiology](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/organism/physiology.py#L481-L505) owns per-zone CPU FP64 ATP fraction E and adenosine A, with held effective load L (raw caller load plus calcium load). It advances exponential relaxation within each phase, not Euler:
```
E* = r/(r+bL);       E(t) = E*+(E(0)-E*)exp(-(r+bL)t)
A* = pL/(c+pL);      A(t) = A*+(A(0)-A*)exp(-(c+pL)t)
A*/(1-A*) = (pr/bc)(1-E*)/E*
```
Here r and c are phase-dependent recovery and clearance; b and p are native burn/production coefficients. At the pinned defaults r=c in awake and both are multiplied by 3 in sleep, while p=2b. Thus A*=2(1-E*)/(2-E*) in either constant phase. This **nonlinear deterministic relation** means a stationary load sweep cannot independently identify the two causal axes. It is not a claim that two columns must have linear correlation exactly −1, nor that transient independent states or a full global physiological equilibrium are impossible.

**Native consumers (scope):**
- [MoECortex context admission](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cortex/moe_cortex.py#L3395-L3430) separately supplies local ATP to neuron energy and lambda_atp, ADO to local ado_i and A1 transmission gain. These upstream column effects are source-audited, **not causally quantified here**.
- [Mesh consumer](https://github.com/GitMaxer/lane1beta/blob/4aa429014f4a06ddc96b5140081389e98d477b6b/ziwago/cortex/moe_cortex.py#L2240-L2296) independently uses E / (1+(A/.35)^2), multiplies the per-zone projected events by the chemical, routing and global gains before winner/recurrent competition. Loaded zones may lose the competition despite strictly nonzero gain. Mesh retains final −1 silent / −2 recurrent source semantics and computes actual eligibility.

## 2. Evidence from the actual Physiology owner

Twelve `OrganismPhysiology.advance` cases: two held phases (awake/nrem), three actual durations (1, 7, 25 ms), initial values at the analytic fixed point versus independent off-manifold ATP/ADO initial values. Raw load [0,.1,.4,.8], per-zone calcium [0,.03,.05,.1] are declared controlled inputs. Native effective load, native phase, actual tick and time were verified; 25 ms uses the actual integration substeps. Initial phase was explicitly set on disposable state and every interval was confirmed not to transition. Global pressure remains dynamic, so we claim **only zonal held-load endpoints**, not stationarity of all chemical states.

Maximum endpoint error vs exact held-load solution **1.11e−16**; maximum stationary curve arithmetic discrepancy **2.22e−16**. All 12 cases passed. Fixed-point repetition and off-manifold trajectories qualify the implemented equations; the latter preserve the ability to independently initialize E and A. Initial full owner hash restored exactly, tick/time=0. No copied biology or adaptive supply introduced.

## 3. Native controlled factorial at the Mesh boundary

Actual fresh stock `SparselyGatedCorticalMoE(4,64,64)`, one actual `OrganismPhysiology` owner per producer, seeds 71 and 97, 12 ticks each (24 actual frames). Declared caller held load [.15,.25,.35,.45], Ca zero, repeated input tensors .8 / 1.2 / 1.6, no training. The stock external context receives the actual owner bundle/zone pools/load, with contiguous native clock and exact matching tick_id. This producer is a real Cortex/Mesh component driven by controlled inputs, not full Flat speech or inferred measured integrated-Flat load.

On each frame the actual source spikes, route, prediction error, global/reference chemistry and pre-Mesh state are captured. One disposable same-owner Mesh replay is restored to the exact pre-tick snapshot each time. **The intervention is directly on a detached copy of `MeshChemicalSnapshot.zone_state` only, NOT a change to the live Physiology owner or its global bundle.** Freeze all actual source vectors, route, load column, other zones, global scalars (including p_release/ACh/NE), weights, topology, phase, prediction error, input clock and prior recurrence. Thus this isolates native zonal Mesh consumption, not the upstream ATP/ADO effect on spike generation, process-S, or mean f_mod. It deliberately does not pretend the two axes remain decoupled throughout live whole-organism physiology.

2×2: ATP .35/.85 × ADO .1/.75 (dimensionless existing model states; experimental values, not biological constants). The target zone is the first eventful zone with a nonzero route weight, otherwise zone 0. This source-availability rule was fixed before the final two-seed run; never selects on a decoder score or candidate outcome. The wrong-zone control applies E=.35,A=.75 to another actually silent zone. No manufactured silence: 16 actual naturally silent frames, 8 source-eventful frames (four on each seed). Stock replay must match actual full returned activity/winners/final_source/eligibility and complete native Mesh state hash. Every arm changes only the declared snapshot fields, checks unchanged weight-map/RNG/chemistry owner, measures actual native pattern and restores the full replay owner byte-exact to the pre-tick snapshot.

### Results

144 one-tick native Mesh calls (24 stock replay + 96 independent factorial + 24 wrong-zone), all exact rollback. 24/24 stock replay complete state hashes identical to actual producer. 24/24 wrong-zone intervention pattern/eligibility unchanged; all 64 factorial arms across 16 naturally silent frames identical to their stock pattern/eligibility (existing recurrent activity is preserved, not reclassified as new source). Local gain followed the stated formula for all 96 factor arms; all 96 paired directional inequalities (ATP high >= low at fixed ADO, ADO low >= high at fixed ATP) passed elementwise on actual output.

| Direction at fixed other axis | Eventful frames with nonzero activity change | Eventful frames changing actual final_source |
|---|---:|---:|
| ATP high vs low, ADO low | 8/8 | 8/8 |
| ATP high vs low, ADO high | 1/8 | 1/8 |
| ADO low vs high, ATP low | 5/8 | 5/8 |
| ADO low vs high, ATP high | 8/8 | 8/8 |

Largest actual elementwise ATP contrast 0.4574347; ADO contrast 0.6272198 (native Mesh activity units, not rates, joules or accuracy). Max actual final_source changes per eventful contrast: 30/64 destinations ATP, 37/64 ADO. Four local gains approximately .323585, .062591, .785849, .152007 (E low/A low; E low/A high; E high/A low; E high/A high). The masking by winner/recurrent routing is real; continuous gain does not imply a categorical change for every source or every state. Differences are one-step causal effects on observed output and write eligibility, **not actual accepted learning updates**. No candidate training, retention, EOS or language quality outcome. Each stock producer, replay owner and physiology owner restored exactly at trajectory end with clock reset; caller Torch and Python RNG restored. The raw receipt records actual pre/post hashes, source values by physical frame, source counts, branch outputs and per-arm restores; not user records.

## 4. Decision and next step

Qualify the stationary confound and separable *local consumer* causes in the tested native scope. The result argues against using held-load equilibrium sweeps alone to calibrate an ATP vs ADO regulator. No new adaptive supply function is warranted: both channels are already causally live at this boundary, and increased event activity/frequency is not evidence of more accurate behavior. Future stronger work should independently intervene at the actual live Physiology→Cortex seam with matched physical load/phase, audit global pressure and local delivery, then require native acquired/heldout content+EOS, old retention, realized accepted updates, cost and exact rollback before proposing any bounded adaptive supply. Keep #28's once-only actual represented credit/debit separate; no second owner, duplicate debit, or inferred physical energy from these normalized values.

## Reproduce / tests

Linux cloud CPU only, one thread, Torch 2.16.0+cpu. Actual source pin and SHA256 of both source files verified by the executed probe, not silently updated. No source modifications in the working checkout. Tests use actual component paths with no saved checkpoint, model download, or external corpus. From repo root (with actual project dependencies installed):
```bash
P=reports/research/native_validation_roadmap/metabolic
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -B "$P/metabolic_probe.py" > new-receipts.jsonl
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -B -m unittest discover -s "$P" -p 'test_*.py'
```
3/3 focused tests passed (actual source hashes, 12 Physiology cases, six-tick native Cortex/Mesh factorial/restore and controls). The final actual two-seed CLI run also passed. On the read-only cloud this exact Python code was executed in memory from the pinned checkout; published files are the same source. `receipts.jsonl` is the unmodified final 40-line stdout. No full repo CI invoked for this report-only commit; no main/runtime change or activation.
