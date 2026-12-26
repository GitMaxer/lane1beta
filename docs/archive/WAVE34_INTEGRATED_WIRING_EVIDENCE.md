# Wave34 — physical reward admission, temporal replay provenance and wiring delivery

Base `9ff448f4eee4896405f69820fe9e8d636948f756`. CPU only; no G3 checkpoint, GPU, native training campaign or topology mutation in this audit.

## Reproduced defects

1. **Cross-owner reward admission** — real `tiny_core()` physical action commitment (action 6, learnable ticket 1): set `chemistry.s.da_phasic=NaN`, settle reward=1. Baseline raised `da_phasic must be finite` but ticket was consumed, critic changed, and full runtime SHA changed. An internal admission hook now runs only after candidate action weights and reward are validated, immediately before committing action state. Chemistry rejection leaves ticket, candidate weights, counters and evidence unchanged. A valid retry consumes exactly once; stale/invalid IDs do not deliver RPE. This is a staged admission contract, not a general distributed rollback for arbitrary callback failures, OOM or corrupted tensor owners. Chemistry's reward owner separately checks its own state.
2. **Delayed replay credit** — real native output at tick 1, then tick 2 with different sensory input. The first expert's `_last_x_ff` changed. `record_credit` on old output stored exactly the tick-2 afferent, not tick-1. The native frame path now rejects receipt with a nonconsecutive or noncurrent physical tick sequence or inconsistent exposed zone set, before replay and memory writes. Legacy frame-less fixtures retain compatibility. The guard does not retroactively grant per-tick historical synaptic credit; a future version needs immutable per-event records and actual captured afferents. Same clock is a necessary, not sufficient, identity condition across restore branches.

Normal root-only parity on identical seeded CPU tiny native specimen: 12/12 state/plan/settlement receipts exact; after four trained presentations, full SHA `81438b97f536674fc2c650c9710561e3574756a409a9a20d466f959341d0f01d`, after valid + duplicate settlement `2111bb4684c65e3230f6f7b6b9a1a16f0c6f0d12c8de6ac7c86da62094ad2d56`. Targeted 93 pass, one independently reproduced base fixture error (`_neuromod_reference`); replay regression group 85 pass, one already known stale AST test checking wrapper instead of `_tick_impl`; Mesh audit 10 pass. No rewriting model goldens.

## Read-only structural → delivered wiring ledger

`tools/probes/mesh_delivery_audit.py` consumes real contiguous ZoneEventFrame evidence and an explicitly caller-verified fixed sparse map. Distinguishes inactive, exposed silent, observed spiking, potential positive-edge reachability before gates, raw winning proposal, actual final zonal source, recurrence that overrides a raw proposal, recurrence without any raw proposal, and silence. Validates all raw paths from actual positive spikes and weights, forbids mismatched/repeated frames and source identities, checks final source/activity conservation. Empty denominators are unavailable, not zero. Measures destination coverage and effective number of final fresh-source zones `exp(H(p_z))`. Not a claim of information flow, chemical equilibrium, edge influence, or pruning safety.

For one destination in one batch/tick, the final source is exclusive. Thus `total = fresh + recurrent + silent`; `raw wins_z = final wins_z + recurrent vetoes_z`. Potential reachability given positive spikes and sparse contacts is an upper support bound prior to ATP/Ado and WTA; it is not an amplitude measurement. Low final/raw ratio isolates recurrent competition from low raw/reachable ratio (qualification/competition combined); low exposure vs low spiking are separated. A high count does not prove semantic value, nor low count dispensability.

Actual Mesh operator CPU fixture, **synthetic** `16×1024`, K=4, 20 consecutive physical ticks, 3 rotating exposed zones, Bernoulli 4% source population activity, fixed map and no chemistry/learning. Raw report `wave34_mesh_delivery_cpu.json`:

| Observation | Count |
|---|---:|
| Total destination-ticks | 20,480 |
| Final fresh zonal | 7,605 |
| Final recurrent | 12,093 |
| Final silent | 782 |
| Recurrence overriding actual raw proposal | 255 |
| Recurrence without a raw proposal | 11,838 |
| Effective number of zones by fresh delivery distribution | 15.387 |

This particular transient has 59.05% recurrent final destinations, but only 255/7860 positive raw winners vetoed by recurrence. A simplistic recurrent fraction metric would misdiagnose widespread suppression; most recurrence filled destinations without any fresh raw proposal. **No G3 inference**: actual G3 may differ radically. Test on a real integrated tiny core proved audit did not mutate the exported runtime SHA.

## Research path for efficient wiring without arbitrary rewiring

1. Run frozen-map ledger by semantic family and legal prefix on exact G3 only after A–G preflight for new runtime. Add provenance of per-zone gate, native ATP/Ado and physical tick. Classify structural, exposure, metabolic, inter-zone and recurrent bottlenecks separately. Do not equate aggregate spike rate or feature norm with message delivery.
2. Pair matched-state perturbations at fixed target prefix with actual route masks and measured response. For a route/group edge weight intervention δ, estimate signed native Δh (and Δtarget content margin, EOS, event mask, protected retention) at same restored state; distinguish single-step causal response from downstream divergent trajectory. Maintain learned slots and anatomy. If event signature changes, treat it as a new regime, not derivative of smooth response. Native perturbations must have receipts and exact rollback.
3. Solve **offline** budgeted contact utility tradeoff using measured Δsemantic margin / (synaptic events, wall clock, ATP/load), with no degeneration in protected or corridor checks. Rigorous minimax across family groups; avoid post-hoc removing low-use links. Compare against degree-preserving/shuffled/no-op controls and high-/low-utility matched interventions. Any topology change is a *separate* versioned anatomy experiment, not compatible slot import into current G3.
4. Delay optimization eventually could use differentiable event times on external reduced models; exact EventProp gradients assume a specific continuous-time neuron/event system, not automatically valid for discretized ALIF with chemical gating/threshold resets. Delay ring provenance must preserve physical timestamp, not number of times a dormant zone ran.

Primary sources, useful as inspiration rather than proof of Lane1 results:
- Bassett et al., *Efficient Physical Embedding of Topologically Complex Information Processing Networks in Brains and Computer Circuits*, 2010: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1000748 — physical wiring cost trades off with topological complexity; not just minimal cable length.
- Battaglia et al., *Dynamic Effective Connectivity of Inter-Areal Brain Circuits*, 2012: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1002438 — identical structural motifs can express different effective dynamics; route utilization is not invariant to state.
- *Inferring causal connectivity from pairwise recordings and optogenetics*, 2023: https://doi.org/10.1371/journal.pcbi.1011574 — interventions and confounds matter; source accounting alone is observational.
- *Efficient event-based delay learning in spiking neural networks*, 2025: https://www.nature.com/articles/s41467-025-65394-8 — exact event/delay gradients under specified model; recurrent structures and event frequency alter efficiency.
- *DelGrad*, 2025: https://www.nature.com/articles/s41467-025-63120-y — hardware event timing and delay gradients; not directly portable without parity.
