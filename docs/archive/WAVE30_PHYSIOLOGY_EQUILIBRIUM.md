# Wave30: analytical physiology operating envelope (2026-12-26)

Source: exact reduced `OrganismPhysiology` at baseline `a9230fdec6ccd99fadb5b34cc41ac42e7b4eecf7`, `ziwago/organism/physiology.py` methods `_switch_targets`, `_integrate`, `_check_phase`, `f_mod`. This is a fixed **effective** load and drive analysis, not a biological calibration, native G3 observation, or proposed change to the live physiology switch. Code: `python -m tools.probes.physiology_equilibrium --simulate` (standalone one-zone actual physiology fixture; no full organism/checkpoint/GPU). CPU tests in `test_wave30_physiology_equilibrium.py`.

## Continuous switch is not intrinsically bistable under default held inputs

Define v=VLPO, o=orexin, S=global pressure, q=min(1, ox_baseline+ox_drive_gain·drive), a=pressure_gain, b=VLPO inhibition by orexin, c=orexin inhibition by VLPO. For fixed S and drive, the implemented continuous relaxation targets give

```
v = sigmoid(a(S-theta)-b o)
o = q exp(-c v)
S(v) = theta + [logit(v)+b q exp(-c v)]/a
```

When a>0, the inverse stationary curve is strictly increasing if

```
max_{0<v<1} b c q v(1-v) exp(-c v) < 1
v_max = 2/(c+2+sqrt(c²+4))
```

The derivative of the inverse curve is `[1/(v(1-v))-bcq exp(-cv)]/a`. Thus the inequality proves a unique equilibrium (also for finite fixed S when a=0, by crossing sign argument); it does **not** prove global contraction of the coupled nonlinear discretized dynamics. At equilibrium the 2×2 continuous Jacobian has negative trace and determinant `(1-bcvo(1-v))/(tau_v tau_o)>0`, implying local continuous-time stability. This is not a full closed-loop stability certificate. If bound ≥1 the tool says inconclusive, not multistable. For default b=3,c=4,q=.6..1, upper bound .518219.. .863698<1. The numerical tool uses scaled eigenvalues, a bracket residual check, a small near-unit margin, and reports unresolved when a finite-precision equilibrium or threshold cannot be located; stationary threshold values are analytic estimates, not interval-arithmetic certificates. The actual hysteresis in the phase machine is real but should not be attributed to intrinsic two-equilibrium bistability in this held-input subsystem.

A biologically grounded reference for the distinction is Phillips & Robinson, [quantitative sleep–wake model (2007)](https://doi.org/10.1177/0748730406297512), and [comparison of two-process and mutual inhibition models (2014)](https://doi.org/10.1371/journal.pone.0103877). These papers do not validate Lane1 parameters or its time compression. Defining hysteresis thresholds is not the same as demonstrating a biological flip-flop bifurcation.

## Load and plasticity envelope

For stationary homogeneous **effective** load L, awake ATP and local ADO obey the exact linear differential equations in `_integrate`:

```
E* = recovery/(recovery+burn L) = 1/(1+1.2 L)
A* = production L/(production L+clearance) = 2.4 L/(1+2.4 L)
S* = A* (awake only)
```

Global pressure gate closes at S>=.6 ⇒ L≥.625. Mean ATP gate closes at E<=.2 ⇒ L≥3.3333. The sleep trigger also requires VLPO>=.6 and orexin<=.15, so with the unique held-input equilibrium the required pressure is higher than .6. Under fixed drive 0/.5/1 the stationary sleep threshold is S≈.647396/.651932/.656468 and L≈.765019/.780419/.796225. Consequently a held-load interval exists where the global learning gate is closed while the steady-state phase remains awake. This is a target diagnostic, **not a claim that natural G3 load is constant or enters that band**. In sleep pressure decays independently; ATP can recover only to `r_sleep/(r_sleep+burn L)`. For ATP wake threshold .8, uniform **sleep** load must be below .625 to recover from below the threshold in finite time (at equality equilibrium is .8 approached asymptotically). Sustained higher load can prevent wake even after pressure is low. A physical sleep phase normally changes load, so this is not evidence that the actual organism is trapped.

Heterogeneous zones: for positive rates A*(L) is concave, E*(L) convex, so global mean A*≤A*(mean L) and global mean E*≥E*(mean L), under the fixed-load assumptions. Uniform diagnostic bounds cannot replace per-zone energy gates or local ADO receptor state. Mean ATP may be adequate while a high-load zone has no local learning availability.

Actual standalone CPU reduced physiology, 60,000 compressed model ms, 100-ms output sampling (internal integration steps unchanged), constant drive=0, calcium=0:

| L | Final phase | Pressure | ATP | VLPO | Orexin | f_mod | Phase transitions |
|---:|---|---:|---:|---:|---:|---:|---:|
| .5 | awake | .545455 | .625000 | .175657 | .297169 | .406250 | 0 |
| .7 | awake | .626866 | .543478 | .525602 | .073297 | **0** | 0 |
| .8 | nrem | ~0 | .757576 | .000124 | .599704 | 0 | 1 |
| 1 | nrem | ~0 | .714286 | .000124 | .599704 | 0 | 1 |

At .7, 496/600 sampled endpoints had zero f_mod despite staying awake. This is endpoint sampling, not exact zero-gate physical duration. At .8 and 1, remaining sleep load prevents ATP attaining .8. E/A/S analytic predictions agree with native one-zone simulation at held load; no G3 coverage or generation claim. Independent pytest: 22/22 CPU tests, including actual integrator and equilibrium source parity.

## Recommended next controlled experiment (not a change to native thresholds)

Collect exact same-organism per-physical-tick effective load, ATP/ADO by exposed zone, global S, VLPO/orexin, phase and `zone_learning_enabled`, global f_mod, true applied learning receipt. Report fraction of awake ticks with zero gate by reason (global pressure, global/zone energy, eCB or external learning control separately); cumulative active opportunity and actual weight-update counts by zone; time to natural recovery with its measured sleep/replay load. Do not equate awake ticks with training ticks, artificially reduce load, switch off chemistry, or modify thresholds to force a result. Compare same seeded natural control and externally trained candidate, equal task/physical-budget; measure genuine retained content and raw generation. Only then decide whether switch thresholds/gains or sleep replay budget merit a distinct opt-in scientific experiment. This connects external trainer cost x to actual available plasticity rather than merely wall ticks.

## NO concentration vs max-normalized actuator: source-free tail

Actual `VolumeTransmission` implements fixed spatial smoothing of emission and local temporal decay, not a fully time-evolving diffusion PDE. Its `ltp_field()` is `no/max(1e-6,max(no))` per batch row. After source shuts off, at fixed spatial shape, raw field decays as `F(t)=F(0) exp(-t/tau_no)`, whereas the normalized peak stays **1** until `t_floor=tau_no·log(peak0/1e-6)` for peak0>floor. With peak0=1 and tau=1000 ms, t_floor≈13,815.5 ms. At 1,000 ms concentration .367879, normalized peak 1; at 10,000 ms concentration 0.0000454, normalized peak still 1; at 14,000 ms concentration 8.3153×10⁻⁷, peak falls to .831529. This is reproduced on a source-free double-precision native `VolumeTransmission.step` fixture, not an actual G3 trajectory or evidence of pathological learning. Under simultaneous new sources shape can change. Downstream `GenesisSynapse.learn` uses this field in a positive heterosynaptic term multiplied by error, presynaptic trace/mask and f_mod, so the normalized field itself is NOT a weight update.

This is a scientific design seam: spatial-relative normalization intentionally loses absolute amplitude and can decouple effective LTP timescale from raw NO lifetime. Do not silently change it. Compare same-anchor native OFF/control/absolute Hill saturation (`NO/(K+NO)` with K calibrated from real traces) or spatial-normalized times separately as explicit research arms, preserving measured prior learning and tracking actual raw NO + weighted LTP. Corrected the unit conversion comment only (0.33 μm²/ms=330 μm²/s, if calibrated physically); index distance is not a measured tissue geometry. Neither a real diffusion PDE nor a new gain law is enabled.
