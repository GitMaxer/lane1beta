# Round 03 energy — dormant-zone calcium exposure and pump load chronology

Base `82f315322ad0b1037086d3242b4d710b5edf67c9`. CPU Python 3.12, PyTorch 2.6.0+cpu. Observation-only experiment, no runtime/kernel/main/G3/official trainer changes, no GPU use. Real reduced Flat `life.tick`, not an invented toy energy function. Synthetic fixture seed83, 3×32, initial Ca=3 in all columns, refractory=100, ordinary tauCa=400ms; target zone2 withheld with native route lock `[0,1]`, then `[1,2]` at ticks15–16. No target-zone spikes; no learning. A fully active control includes zone2 from tick1.

## Falsifiable physics/accounting hypothesis

The existing opt-in SCCO `calcium_policy` describes additional calcium removal and *explicit* dimensionless pump load per removed trace unit. For a held tick of duration `d`, clearance multiplier `k`, lifetime `tau`, pre-trace mean `C` and genuine emitted spike mean `s`:

```
P = C·exp(-d/tau)·[-expm1(-(k−1)d/tau)]
C_next = C·exp(-kd/tau) + s
explicit pump load = cost·P
```

If a dormant zone really receives the same clearance as its held phase context, the chronological survivor and explicit pump debit provide a falsifiable alternative accounting law. The probe does not assert that a dormant zone *must* pay this law: that is an experimental semantic decision, and the gain/cost are engineering settings rather than calibrated physical energy. However, the existing code does say extra pump work is not free, and rehydration actually removes the trace. `SparselyGatedCorticalMoE.step` overwrites `col._mod_ctx` every tick, `_analytically_rehydrate_column` uses the latest context for the entire missed interval, `USNeuronPool.advance_idle` sets `last_scco_ca_removed=0`, and `IntegratedOrganism._observe_cortical_load` only adds the explicit pump term to active zones. This admits two measurable questions: a dormant pump-work gap under constant phase, and latest-phase bias under changing phase.

## Actual native evidence

Numbers below refer to target zone2. `load·ms` is **dimensionless model load exposure**, not ATP lost or joules. The active current receipt and raw applied load were independently reconstructed using the same actual currents/spikes, default baseline and native pump receipt; no artificial dormant current was invented. Dormant owner Ca is stale by design, so only its existing latest-held projection and later reactivated owner are compared to chronology. Missing observed dormant calcium is represented as `None`, distinct from the numerical zero currently supplied to physiology.

| Scenario | Dormant pump-only exposure under held law (ticks1–14) | Native dormant explicit pump charge | Chronological Ca at tick15 | Actual reactivated native Ca (mean in FP64) |
|---|---:|---:|---:|---:|
| NREM14, mode off (k=1) | 0 | 0 | 2.8895833 | agrees within 5e-7 |
| NREM14, calcium (k=8, cost=.25) | .1600661 | 0 | 2.2224547 | 2.2224545 |
| NREM14, calcium_costly (k=8, cost=4) | 2.5610574 | 0 | 2.2224547 | 2.2224545 |
| Awake8+NREM6, mode off | 0 | 0 | 2.8895833 | agrees within 5e-7 |
| Awake8+NREM6, calcium | .0726479 | 0 | 2.5564314 | 2.2224545 |
| Awake8+NREM6, calcium_costly | 1.1623662 | 0 | 2.5564314 | 2.2224545 |

- In all dormant observations the target raw load was the baseline `.05`, current explicit charge was `0`, and the numeric Ca input was `0` (not an observation of zero trace). In constant NREM at reactivation the native materialized Ca matches the chronological survivor. Only tick15's own explicit charge is reported (`.1569410563` in costly mode), not the preceding missing exposure.
- Mixed phase: at tick14 the existing latest-held projection is `2.267351...` against chronological `2.6080747062`; actual reactivation at tick15 gives `2.2224545479` versus `2.5564313669`. Ratio `exp(-(8−1)*8/400)=exp(-.14)≈.869358`, about **13.06% lower**. Eight awake intervals were retrospectively aged at NREM clearance. The actual rehydrated state (not merely an idle estimate) corroborates the history mismatch; the native held chronological physics is not altered by this diagnostic.
- Fully active cold-free control passes analytic calcium and explicit charge at each tick, ruling out the same discrepancy in exposed current events. Off control shows no pump-only debt and correct constant-rate rehydration.
- One-tick causal seam: native physiology consumes the **previous** observation (`zone_load == previous_load` exact at every captured tick). For mixed costly tick15, previous dormant held pump amount `.1841720345` changes the hypothetical held effective load only from `.05` to `.2341720345`, keeping already-recorded initial ATP/Ado and actual NREM phase fixed. Independent held relaxation matches the native baseline ATP/Ado exactly (error 0); pump-only counterfactual `ΔATP=-3.6819013831e-5`, `ΔAdo=+7.3625657734e-5` for **one** interval. This is not a full closed-loop altered-phase simulation, not evidence that a G3 would respond similarly. The separate potential dormant Ca-dependent load signal is recorded explicitly, but **not** added to this pump-only counterfactual.

### Why not bill all dormant debt at reactivation?

The physiology follows `dATP/dt=recovery·(1−ATP)−burn·load·ATP` and `dAdo/dt=production·load·(1−Ado)−clearance·Ado`. Local state/chemical phase and load vary through time; a deferred sum at wake is generally not equivalent to charging its original tick. Even in a constant k/cost dormant span, a geometric receipt can certify total theoretical removed units:

```
Σ P_j = C0·exp(-d/tau)·[-expm1(-(k−1)d/tau)]
        ·[-expm1(-m·k·d/tau)] / [-expm1(-k·d/tau)]
```

but exact chronology remains necessary for causal ATP/Ado admission.

## Offline diagnostic implementation and possible next step

`tools/probes/nightlab_round03_energy.py` captures a fully materialized anchor SHA and exactly one native event frame per elapsed tick, verifies tick and zone identities/current binary events, distinguishes active measurement from dormant projection, records actual raw load, previous applied load, current owner ATP/Ado and active-only pump receipt. A pure read-only chronological ledger then computes expected per-zone held exposure. It rejects missing ticks, stale event frames, duplicated zones, invented dormant spikes, stale dormant pump or Ca measurements, and future/current load substitution. A held-phase sensitivity is authorized only if its independently predicted baseline ATP/Ado matches the actual recorded native state; otherwise abstain. A phase transition *inside* the interval also prevents the one-step estimate. It is an offline CPU forensic instrument, not a new loss, controller, biological mechanism, or production event handler.

A future **experimental** O(Z)-state candidate could hold cumulative dormant hazard `H+=k·d/tau` and the scalar chronological Ca mean per zone. In the absence of spikes, readout projection and later rehydration can use `exp(-H)` once, with causal per-tick pump cost and explicit one-tick source stamps; no need to tick every dormant neuron's membrane. Before using this on actual G3: decide whether dormant clearance is a physical actuator or only observation policy; keep measured vs projected Ca source semantics; version/store exact exposure provenance and rollback state; never synthesize missing historical `H` from older checkpoints; check ordinary scale1 parity and native full event receipts. Changing hidden Ca input or charging ATP/Ado is a new model intervention, not justified by this diagnosis alone.

## Verification

- 12 new tests, selected targeted suite **43 passed, 0 failed** with `tests/test_nightlab_03_energy_receipts.py`, `tests/test_night02_calcium_conservation.py`, `tests/test_calcium_metabolic.py`, and `tests/test_v20_metabolic_i07_regressions.py`. Read-only anchor/capture verified before/after canonical state SHA. Seven case/mode pairs ×16 real ticks = **112/112** exact observer/plain raw full-state and spike-frame digest matches. All **336/336** zonal ATP and Ado owner mirrors matched, max independently reconstructed raw load residual **0.0**, and **315/315** post-first-tick held-phase local response receipts reproduced baseline. No code change in `ziwago/`.
- Repro with `PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round03_energy.py --case mixed --mode calcium_costly --parity`; choose `nrem_all`, `always_active`, `off`, `calcium` for controls. See [round-03-energy-evidence.json](round-03-energy-evidence.json) for exact evidence rows, SHA receipts and owner/load reconstruction counts.
- Not a G3 occurrence or a measured performance/energy gain. CPU exact ordinary parity shows observation-only behavior. No dead-zone charge admitted, no skipped event inserted. Physiological units and threshold policy remain the existing engineered model; no claims about real biological pumps, cognition or language quality.

Ranking: **E5 / I3 / C2 / R1 = 12**. Actual native evidence & explicit donor state; impact conditional on opt-in SCCO mode and actual dormant/phase history; modest diagnostic and prospective protocol cost, low risk for read-only observation. Report a verified chronology/charge-gap study, but keep direct accounting or state-law intervention deferred pending scientific acceptance.
