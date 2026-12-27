# Wave37 — physical time ownership, passive aging and HetSyn admissibility

Pinned baseline `a18c5f03423eeaf1bc414ccc47d6cdca9fa34d0a`. No GPU/G3, no default native physiology equation changes.

## Verified corrections

- **Legacy standalone clock: teaching gate must not choose physical event order.** The historical active legacy path spends presynaptic vesicle resource before exponential recovery; the historical closed gate used `advance_time`, which recovers before spending. These are different discrete event schedules. The existing active legacy formula tests explicitly required the former. Preserve that standalone schedule, including active legacy output, and use it for the closed and quiet legacy paths as well. The production external clock retains its own existing recovery-before-spend ordering. An internal legacy schedule is forbidden for externally clocked owners. One historical closed-gate test's resource expectation was explicitly inconsistent with the active legacy tests; update only that expectation and preserve the original trace assertions.
- **Passive spine aging exactly once.** The active legacy path decayed spine health at its clock boundary and again before adding the use signal; the closed and quiet paths decayed only once. Remove the duplicate passive decay. Closed standalone teaching with learning permission retained also ages eligibility and optional HetSyn once, by giving `advance_time` ownership of that interval. Explicit read-only learning-disabled state remains distinct; no durable decay is added to a closed teaching gate.
- **Elapsed range admission.** A positive finite Python elapsed time can exceed representable spine age storage. Reject this before mutation on the clock, split idle, and standalone learn paths. This is a conservative scalar admission check, not a proof against every possible accumulation overflow in a corrupt runtime.
- **HetSyn restored state.** Negative/NaN tau can silently amplify or poison traces; overflowed pending age or invalid ISI EMA could feed the adaptation and mask corrupted data. Validate relevant vectors and unknown tau identity/version before direct elapsed-state mutation. Validation uses the existing packed scalar host read and caches confirmed tau identities outside the runtime tree; valid internally updated tau remains trusted until its tensor version changes. Inference-only tensors have no version counter and therefore bypass the decay cache. This does not claim rollback of an arbitrary larger enclosing callback if corrupt state is encountered downstream.

## Primary studies and rigorous research direction

- Yagishita et al., Science 2014, [A critical time window for dopamine actions on structural plasticity of dendritic spines](https://doi.org/10.1126/science.1255514): the measured ability of later dopaminergic activity to modify striatal spine structure depends on its interval following glutamatergic activity. The study supports explicitly timed eligibility windows, not stopping a biological clock when a modulator is absent.
- Fisher et al., Nature Communications 2017, [Reinforcement determines the timing dependence of corticostriatal synaptic plasticity in vivo](https://www.nature.com/articles/s41467-017-00394-x): local pairing and later sensory reinforcement establish a finite eligibility window. Timing and behavioral reinforcement are distinct measured quantities; Lane1 must not infer the original eligible contact from a later arbitrary state.
- Sjöström et al., Neuron 2001, [Rate, timing, and cooperativity jointly determine cortical synaptic plasticity](https://doi.org/10.1016/S0896-6273(01)00542-6): rate, relative event timing and cooperative input influence cortical plasticity jointly. Batch-averaged activity and physical eligibility need separate measurements.
- Holtmaat et al., Neuron 2005, [Transient and persistent dendritic spines in the neocortex in vivo](https://doi.org/10.1016/j.neuron.2005.01.003), and Yang et al., Nature 2009, [Stably maintained dendritic spines are associated with lifelong memories](https://doi.org/10.1038/nature08577): persistent and transient synapses can have different experimentally observed timescales. Lane1's spine-health variable is a model heuristic, not a calibrated prediction of actual lifetime.

### Analytical order difference, and actual owner witness

Let r=exp(−h/500), f=.05, d=.15x. For the unclipped affine region, expenditure-before-recovery produces

```
legacy:  1 + (u - d - 1)*r
native:  1 + (u - 1)*r - d
difference = d*(1-r)
```

With the implemented floor, spend-first can be above the floor immediately after recovery, while recover-first can remain at the floor. Thus the schedules are not interchangeable. This is why the patch makes each owner internally coherent without forcing all owners onto one schedule.

Actual isolated CPU `GenesisSynapse(2,2,density=1,eta=0)` with u=.55, health=.4, eligibility=.25, zero tags, pre=[1,.25], zero error and post, 10 ticks ×32 ms, HetSyn enabled. Values shown below for the first contact:

| Source / owner | u after 10 | health after 10 | eligibility after 10 | HetSyn allocated |
|---|---:|---:|---:|---|
| pristine legacy open | .10889525 | .11107246 | .18153723 | yes |
| pristine legacy closed | .05000000 | .21078183 | .25000000 | no |
| revised legacy open | .10889525 | .21078183 | .18153723 | yes |
| revised legacy closed | .10889525 | .21078183 | .18153723 | yes |
| native external, both sources | .05000000 | .21078183 | .18153723 | yes |

The open legacy passive spine double-decay was a factor of `0.998^(2*320)` instead of `0.998^320`. After the correction, the legacy gate alone no longer changes resource, spine aging, eligibility aging or HetSyn elapsed state on these fixed events. This witness contains no learning-induced strength change (eta=0) and is not a G3 observation.

**Next read-only experiment:** compare exact native physical event stamps, measured presynaptic release availability, and clock ownership over same-anchor native prefixes. Distinguish a missing learning signal (eligibility ages) from an explicitly frozen evaluation interval (rollback/restoration governs it). A bounded delayed-reward sweep at 0, .3, .5, 1, 2 and 4 seconds after a fixed measured event can check effective credit timing and contact selectivity, alongside free-generation and retention gates; there is no justification to transplant the cited biological time constants directly into Lane1.

## Verification

- 196 targeted CPU tests passed, one independently known preexisting PDSR counter assertion deselected. Of 13 new fixture cases, 11 independently fail pristine and pass revised; two are unchanged negative-glutamine compatibility controls.
- Native ordinary SHA parity in independent processes: real externally clocked 2×32 MoE with HetSyn opt-in, 10 alternating routed learning/frozen physical ticks and four SOC calls: `298333afa60e416076db7839087a5de12493a5aaa2e3f5bbd9b45620e614cfc4`; external HetSyn six clock/learning calls: `f1a650eb1574499118fc135633d35aedfc8e99df95962283d150e95d82338349`; controller `27aa043a5224d4e7ffa08f3163bbe3ecbfab041790079e544b9924436bfff111`. All three exact against pinned baseline. The additional narrow guard forbids explicit legacy schedule override in externally clocked owners and rejects nonfloating restored tau/trace types.
- All existing active legacy formula assertions retained unchanged. Closed legacy prior resource expectation corrected openly because it was incompatible with gate invariance. No universal cross-owner resource schedule unification, no full G3 validation or language performance claim.
