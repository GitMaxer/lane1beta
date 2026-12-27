# Round 02 — conserved physical-zone exposure across Mesh recovery windows

Baseline exact research head `29cdbde601925be3d0eb444c9323f4ad04b4f243`; 27 Dec 2026 06:00 Sofia round. Independent CPU Python 3.12, PyTorch 2.6.0+cpu, pytest 9.2.0. No GPU, G3, checkpoint, main, trainer, physical coefficients, or default learning policy changed.

## Hypothesis (E5/I4/C1/R1, score 15): a recovery window can lose a physically exposed zone from the aggregate output

`Integrated.present` already conserves the union of active expert IDs/names over each window. In full-span bounded recovery (`language_full_window=True`), `_present_language_window` concatenates all physical Mesh frames and spike counts, and combines weighted window means. However it returned the last window's expert ID/name list. This contradicts the raw physical exposure set and `Integrated.record_credit`'s admission requirement; earlier-only zones can disappear from aggregate metadata even though their actual events and averaged gates survive.

**Native controlled reproduction**: assemble the tiny Flat contour with 3 zones ×32 neurons, 64 input, seed19, one tick/window. The first two columns start under real refractory state; zone2 has an actual strong FF contact map. Run the existing integrated physical `life.present` entry twice with controlled native route locks [0,1] and [1,2], only one logical token onset. No spike or Mesh event mocked; fixture uses controlled physical state/weights, not trained G3. Terminal exposure:

| Tick | Actual route | Emitted source spikes | Final zonal destinations |
|---|---|---:|---:|
| 1 | (1,0) | 0 | 0 |
| 2 | (2,1) | 32 | 31 |

Both frozen and plastic arms reproduce. Plastic arm also has both real Mesh eligibility frames. Raw frames have exposure union [0,1,2]; frozen aggregate gates [0.24971199, 0.44464386, 0.30564418], but old aggregate IDs [1,2]. Native `record_credit` rejected **both** arms with `replay exposure does not match the physical presentation` and exact runtime SHA unchanged by rejection. This is a genuine owner receipt bug on the full-window recovery path, not evidence that native default G3 uses this path or any generation claim.

**Candidate:** aggregate the union of each individual window's ID/name list, sorted by ID exactly as `Integrated.present`. Do not change raw frames, instantaneous final fields, gate/spike means, routing, physical clocks, training, or recovery decisions. Existing lightweight probes without named expert fields retain compatibility. The last-window-only legacy path retains its existing semantics. After patch native `record_credit` admits both arms and appends exactly one replay record with unique [0,1,2] columns. Every stored pre-afferent matches that zone's last observed physical frame exactly, including earlier-only zone0; no reconstructed or repeated event.

### Evidence and parity

- Exact previous baseline with first frozen test: 1 failed, 2 passed. Direct baseline controlled plastic arm also reproduced identical rejection and exact rejected state. Final four dedicated cases pass (frozen/plastic full recovery, legacy recovery, same-route dedup and silent control).
- `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_night02_mesh_recovery_exposure.py tests/test_language_event_alignment.py tests/test_voice_delivery_scope.py tests/test_wave34_mesh_delivery_audit.py tests/test_v20_cortical_clock.py --tb=short` — **90 passed**, 6.46s.
- Frozen recovery paired parity on actual fixture, before `record_credit`: exact complete live runtime SHA, raw per-window output/physical frame SHA and aggregate output SHA excluding precisely the corrected active ID/name fields for both full and legacy modes. Full runtime SHA `e5afb851a77e2687fa2a9d8708ca7f81729dcade9a9b670d7c5e21e19b61a110`; legacy runtime SHA `b70014004dd51b73e4a220f1bd51e75d181679cc0e950313f1672bfc3de8e9af`. Before full IDs [1,2], after [0,1,2]. Separate ordinary no-recovery five native presentations compared full raw output plus full runtime SHA each time (10/10, **no projected fields**); identical combined receipt SHA256 `e892e9533aa735311a299e61fc5615fa9db70a2bf6f5cf4a44d1fa5d21313008`.
- Disposition: **verified candidate** for exact review, not main integration permission. Fix protects a native receipt; it does not validate G3, train a model, prove any novel learning rule, or establish that a live trajectory naturally switches routes in this configuration. Controlled route lock provides falsifiable exposure change. Only already-observed union metadata changed.

## Gap observation (E4/I3/C3/R3, score 5): omitted physical ticks are not equivalent to explicit silences

Standalone direct native Mesh `CorticalSynapticMesh(1,1,seed=1,connections_per_source=1)`, identity recurrent graph and default retention, one unit event tick1, gate1, no chemistry. From identical state, compare three explicit zero-input ticks2,3,4 vs direct `integrate` jump to tick4. Measured:

| Arm | Activity at tick4 | Zonal eligibility | Recurrent eligibility | Mesh steps |
|---|---:|---:|---:|---:|
| explicit zeros | .3430000246 | .6141250134 | .9653701186 | 4 |
| jumped clock | .6999999881 | .8500000238 | .6999999881 | 2 |

This distinguishes missing observations from actual nonfiring periods: Mesh advances recurrences/eligibilities once per invocation, not elapsed clock delta. Native Cortex already suppresses stale previous-column spikes after gaps and explicitly ages silent synaptic traces, but Mesh integration allows increasing nonconsecutive ticks. Integrated regular `life.tick` calls Cortex each physical tick; external standalone gap contract exists and intermediate chemistry/event inputs may be unknown. It would be scientifically unjustified to infer arbitrary missing physical tick evidence or replace recurrence with an analytic skip rule. **Deferred experiment-only**: preserve exact current behavior; a future declared gap protocol must specify whether skipped ticks are observed zero, unobserved, or frozen, pin actual per-tick chemistry, compare recurrence/eligibility and final destinations against explicit physical control, then decide admissible optimization. Neither timestamps alone nor present unknown gaps prove an organism learning defect.

Minimal reproducible gap Python snippet:

```python
import torch
from copy import deepcopy
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
m = CorticalSynapticMesh(1, 1, seed=1, connections_per_source=1)
x, g = torch.ones(1,1,1), torch.ones(1)
m.integrate(x, g, None, 1, capture_eligibility=True)
a, b = deepcopy(m), deepcopy(m)
for i in [2,3,4]:
    p = a.integrate(torch.zeros_like(x), g, None, i, capture_eligibility=True)
q = b.integrate(torch.zeros_like(x), g, None, 4, capture_eligibility=True)
for r in [p,q]:
    print(r.activity, r.zonal_eligibility, r.recurrent_eligibility)
```
