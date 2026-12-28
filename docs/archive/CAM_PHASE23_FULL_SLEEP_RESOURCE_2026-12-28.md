# CAM Phase XXIII — Native complete sleep & resource recovery challenge

**Research only; default behavior unchanged.** Parent Phase XXII 7d42b886d8185b67fc45388ab373746640a76a29. Phase XXII proved actual in-bout SWR but no full sleep. In the first full pilot, NREM→REM occurred, then ATP fell below the native wake threshold and REM returned to NREM. The single-bout research scope then refused a second invocation. This phase extends the explicit scope to at most four genuine NREM bouts in the same disposable owner; default is still one. Each admitted attempt requires the real physiology transition tick, exact native sleep-report onset tick, strictly increasing onset, actual NREM and measured ACh/Ado, and unchanged original resident bank. It does not create physical ticks or rewrite REM, sleep pressure, gates, load, or ATP. Native selector's coverage visits start anew each bout; cross-bout coverage is **not** claimed.

## Research and mechanism
- [Sleep promotes downward firing-rate homeostasis](https://www.sciencedirect.com/science/article/pii/S0896627320308606): sleep-state-dependent adjustment of firing rates motivates examining native conductance/rate control.
- [Adenosine signaling to astrocytes coordinates brain metabolism](https://www.nature.com/articles/s41586-024-07611-w): activity-linked supply mechanisms, not direct calibration of the model.
- [Energy paradox in REM sleep](https://www.nature.com/articles/s42003-026-10646-6) (2026): state-dependent differences in metabolism during actual sleep.
- [Sleep loss diminishes replay](https://www.nature.com/articles/s41586-024-07538-2): ripple counts alone insufficient evidence of proper memory reactivation.
- [Energy-aware spike budgeting for continual SNN learning](https://iopscience.iop.org/article/10.1088/2634-4386/ae8627): resource proxy should accompany task performance; our dimensionless simulated ATP is not hardware joule measurement.
- Google [Sleep framework](https://www.research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/) and [preprint](https://arxiv.org/abs/2606.03979): periodic fast-to-stable consolidation and selective rehearsal motivate future actual local slow-reservoir tests; no distillation, external model, RL or synthetic truth adopted here.

For native sleeping physiology, with A the zonal ATP fraction, L the **previous physically measured/charged** effective load, r=3/6000=.0005, b=.0002:
```
dA/dt = r(1-A) - b L A
A* = r/(r+bL)
A(t+1) = A* + (A(t)-A*) exp(-(r+bL))
L_sustainable(A_wake=.8) = r*(1/.8-1)/b = .625
```
At fixed load this is the equilibrium boundary, not a theorem that every tick above .625 prevents waking. Native controller already supplies opt-in SCCO modes: off; phase (conductance and phase-specific rate scaling); calcium (accelerated clearance, charged actual removed units at scale .25); calcium_costly (charge scale 4). Existing code untouched except research scope. No ATP pool edits after explicit matched condition initialization. Model load includes native currents, spikes, calcium/pump work. SWR callback computation itself does not have separately metered joule or ATP charge; no hardware resource claim.

## Fixture and method
Three seeds (17,31,53). Real wrapper constructor with existing repository test pattern substituting only the tiny core construction, actual NREM, cortical SWS, REM, world graph/dreamer, wake callback; empty real wrapper graph. Eight explicit TRAIN presentation trajectories as in XXI, all actual terminal chronology; native sleep wrapper invoked one tick per call, all 4096 bounded physical ticks or actual awake. All five arms restore identical posttraining owner and initial chemistry state (explicit Ado=.7, process-S=.6, ACh=.41; no claim spontaneous sleep). Compare off, phase, calcium, costly using chronological SWR, plus phase native strict SWR (separates resource setting vs actual selection). Record per-tick physical chemistry and cortex clock and previous-load provenance. Independently recompute every ATP update; raw traces compressed losslessly. Free generation from exact pre-sleep state plus independent fresh rollback at actual wake only (8 seen, 4 distinct held-out synthetic cases). No teacher target in forward; score actual common reached first positions separately from exact EOS. Non-waking arms have no wake evaluation, not treated as incorrect or silent. Exact parent default short-sleep parity previously proven in XXII; no production default change this phase.

## Results (actual native traces)

| Arm | Awake / 3 | Ticks per seed | Mean ATP at tick 3000 | Mean measured load (first 3000) | Spikes (3 × 3000) | Tagged replay ticks (first 3000) | Accepted SWR transitions (whole trial) |
|---|---:|---|---:|---:|---:|---:|---:|
| off chrono | 0 | 4096 | .789818 | .746692 | 25994 | 42 | 18 |
| phase chrono | 3 | 3000 | .823474 | .595516 | 19486 | 0 | 9 |
| calcium chrono | 3 | 3000 | .812849 | .611907 | 27430 | 0 | 9 |
| costly chrono | 3 | 3000 | .807202 | .641205 | 26554 | 0 | 9 |
| phase native strict | 3 | 3000 | .823474 | .595516 | 19486 | 0 | 0 |

48,288 physical sleep ticks, independently audited per-tick ATP error ≤1.11e-16. Off enters NREM at request, REM at 2000, returns to NREM after REM recovery lost at 3000; all three trials still NREM at 4096 (mean ATP .774423). The other 12 trials actually complete native NREM→REM→awake at 3000 without forcing recovery. At equal 3000 ticks phase mode lowers measured load 20.25% and spikes 25.04% vs off. These are native simulation proxies, not CPU/GPU speedup, energy savings, or physiological calibration. Phase mode retains the highest ATP margin vs calcium/costly among tested controls; it still loses ATP overall. Phase chronological and strict-native have exactly matching per-seed resource outcomes but different actual observed sequence writes (nine vs zero). Each challenged phase mode still performs 27 local apical SWR updates; separate **tagged cortical replay is completely blocked** by existing SCCO admission in these arms. Off does 42 such ticks across seeds, plus second actual SWR bout after failed wake. More replay alone does not establish better consolidation or retention.

All 144 actual awake generation cases (36 per waking arm, 8 seen + 4 reserve per seed) match the corresponding pre-sleep output and finish reason. No correct complete generation before or after in these tiny fixtures. All 144 common first-position canonical scores exist; average NLL change phase chrono +.002551, phase strict +.002605, calcium +.005386, costly +.005227. No retention/generalization benefit claim. No awake evaluation assigned to still-asleep off arms. No G3 or production checkpoint.

Next phase must address the tagged-replay vs energy recovery tradeoff using a bounded measured resource admission; neither unconditional replay nor blanket suppression is a good acceptance target. No default switch made.

## Artifacts and gates
- `cam_phase23_full_sleep_2026-12-28.json.gz`: lossless raw physical trace, SHA256 `c87e68ba8daaba2b08eb910cfeccc6052ac80d6dba9d961af515f055efe9c7fe`.
- `cam_phase23_full_sleep_audit_2026-12-28.json`: independent receipt audit, SHA256 `773bb808db1e72ada5658688b7957c05dcda9873d2d6501b548097d91ebac6d5`.
- Runtime source SHA256 `d16f7c1bd9d77760febacc28c25706d7ff01a5322e68063d6edf89f711af5cf9`.
- Reproduce: `python -m tools.probes.cam_native_phase23 --out /tmp/phase23.json.gz`; audit with `python -m tools.probes.cam_phase23_audit --inputs /tmp/phase23.json.gz --out /tmp/phase23_audit.json --merged /tmp/phase23_merged.json.gz`.
- Local CPU contract + CAM: **3246 passed, 8 skipped, 15 subtests passed** (253.15 s); NightLab/native generation seam **1007 passed** (75.12 s). Counts overlap.
