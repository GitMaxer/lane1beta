# P0 dynamics behavioral suite

The scenario manifest in `p0_dynamics_scenarios.json` defines short wiring checks
and the long-run acceptance contract. The smoke tests exercise three live input
conditions and verify that the harness reports finite, windowed measurements
without claiming endurance from a short run.

Run the fast suite with:

```powershell
python -m pytest tests\behavioral -q
```

The 1,000,000-step threshold-rate test is an explicit probe, not part of the
default test suite. It follows the `SparselyGatedCorticalMoE` external owner-clock
contract for one cortical column plus its `CriticalityMonitor` and
`HomeostaticController`; it does not establish full-organism stability. The
current measured speed is about 148 steps/s, or roughly 1.88 hours for this
single-column run, so the million-step criterion remains unmeasured. On Windows,
any long run must use the project limiter:

```powershell
python tools\limited_run.py --ram-pct 55 --cpu-pct 50 --log runs\p0_endurance.log -- python tools\probes\p0_dynamics_harness.py --steps 1000000 --output runs\p0_endurance.json
```

Every output records the input schedule, seed, windowed firing rate, active-step
fraction, burst fraction, E/I conductance and charge metrics, energy, local sigma,
weight-row norm percentiles, finite-state status, pathology state, controller
updates, scaling events, runtime, and throughput. The endurance gate is evaluable
only when the full duration and pathology telemetry are present. Every 1,000-ms
firing-rate window must remain in [1%, 5%], state must remain finite, and no
pathology episode, invalid sample, or sampled synaptic-weight pathology event may
occur. Short runs always report `criterion_evaluable=false`.

`runs/p0_baseline_20261121.json` captures the prior fast-path and generation
baseline plus the new 6,500-step external-clock cortical probe. The 6,500-step
probe confirms a short local scaling effect only; it is not the million-step
acceptance result.
