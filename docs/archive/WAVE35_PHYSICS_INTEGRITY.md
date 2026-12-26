# Wave35 — causal event latching, lazy traces and physical parameter admission

Base `179baf4`. No G3 or checkpoint work, no GPU execution, no live parameter or learning-rule redesign.

## Verified changes

- **Causal event snapshot.** The 1D event API accepts views, including views of owner trace or edge-local state. Native `advance_time` mutates trace/eligibility/tag/resource storage in-place; if a supplied event shares this storage, it can read a decayed event instead of the original event, producing different traces and vesicle spending from the same materialized input. The direct 1D path now owns event storage before any write. The ordinary 2D reduction already materializes a mean, so it remains unchanged. The analogous legacy learning admission snapshots 1D error, pre and post inputs. This is not a general alias guarantee for arbitrary caller-owned 2D teaching payloads.
- **HetSyn admission and lazy portability.** A negative elapsed time, wrong-width event, NaN and mismatched restored tau/trace types could allocate or mutate state before failing (or poison it). Validate the event and relevant clock/shape/device/dtype parameters before the direct HetSyn step writes. Combine finite and fired reductions in one host read. On lazy enable after runtime migration, allocate tau/trace on the actual owner device and dtype; the seeded CPU initial sample is unchanged. CPU dtype migration is tested; CUDA migration is not. Full atomicity of larger enclosing callbacks with arbitrary invalid internal tensors is outside this fix.
- **Topology admission.** Previously invalid scalar controls such as NaN BDNF/error or invalid bounds could delete existing edges before a failure or silently ignore the invalid parameter. Validate finite controls, sensible density/budget and prospective sprouting bounds before mutation.
- **Membrane admission.** Invalid passive conductance or negative Mg is rejected before the first physical advance. Basal prediction requires nonzero combined leakage/coupling conductance. In the idealized Mg-block equation, an exactly Mg-free experiment gives one, even when the intermediate unscaled exponential would overflow. This avoids IEEE 0×∞→NaN; it is not a broader receptor model.

## Primary literature and boundaries

1. Jahr & Stevens 1990, [Voltage dependence of NMDA-activated macroscopic conductances predicted by single-channel kinetics](https://pmc.ncbi.nlm.nih.gov/articles/PMC6570236/). Mg-dependent current block is measured experimentally. The simple model here captures that block, but zero extracellular Mg does not establish that the biological receptor has no other voltage-dependent effect.
2. Tsodyks & Markram 1997, [The neural code between neocortical pyramidal neurons depends on neurotransmitter release probability](https://pmc.ncbi.nlm.nih.gov/articles/PMC19580/). A resource-dependent mechanism changes rate/temporal information transfer. Lane1 currently implements an additive decrement, not this full kinetic model; do not identify their parameters without calibration.
3. Vogels et al. 2011, [Inhibitory plasticity balances excitation and inhibition in sensory pathways and memory networks](https://pubmed.ncbi.nlm.nih.gov/22075724/). Event timing and maintained local traces matter for inhibitory adaptation. The standalone `GenesisSynapse.istdp_vogels` is not used by current native column runtime (only a test calls it); its product-of-batch-means and unused dt do not constitute a validated event-timing implementation. No activation or new live rule is proposed here.
4. Morrison et al. 2008, [Phenomenological models of synaptic plasticity based on spike timing](https://pmc.ncbi.nlm.nih.gov/articles/PMC2799003/). Event-driven exponential propagation is useful when event schedules and model boundary conditions are explicit. Repeated numerical updates cannot be skipped indiscriminately when clipping, release, feedback or new spikes intervene.

## Exact isolated resource recurrence and scientific diagnostic

For current externally clocked vesicle resources with positive presynaptic activity *x*, no other modulation and fixed interval *h*, let *r = exp(-h/500)*, floor *f=.05*, depletion *d=.15 x*. The native update is

```
u[k+1] = max(f, 1 + (u[k] - 1)*r - d)
fixed point = max(f, 1 - d/(1-r))
```

This fixed point follows directly from the recurrence: the unclipped affine map has slope r in (0,1), and clipping is nonexpansive. At h=32ms the floor is reached for persistent x ≥ (1-f)(1-r)/.15 ≈ .393. This is a fixed repeated input, not a population event-rate estimate.

Actual isolated CPU `GenesisSynapse(1,1,density=1)` with learning disabled, resource spending enabled, 512 constant-input clock calls per case matches the analytic result (rounded):

| h (ms) | x | native u | analytic u | hypothetical multiplicative comparison* |
|---:|---:|---:|---:|---:|
| 1 | .25 | .050000 | .050000 | .050000 |
| 1 | 1 | .050000 | .050000 | .050000 |
| 8 | .25 | .050000 | .050000 | .289469 |
| 8 | 1 | .050000 | .050000 | .082523 |
| 32 | .25 | .395113 | .395113 | .614079 |
| 32 | 1 | .050000 | .050000 | .259975 |
| 100 | .25 | .793125 | .793125 | .823090 |
| 100 | 1 | .172502 | .172502 | .506707 |
| 200 | .25 | .886253 | .886253 | .894312 |
| 200 | 1 | .545013 | .545013 | .651348 |
| 500 | .25 | .940676 | .940676 | .941943 |
| 500 | 1 | .762704 | .762703 | .781755 |

*The final column is only the mathematical counterfactual `max(f, (1-d)(1-r)/(1-r(1-d)))`, applying proportional release instead of subtraction. No runtime was run with that rule and no proposed biological equivalence or improvement is established.

**Next read-only experiment:** exact same-anchor capture of connected-edge resource floor occupancy, pre-event activity, transmitted effective conductance, physical inter-spike interval, and post-spike response by zone/pathway. Separate active events from silence; compare observed repeated-event trajectories with this recurrence before using a new recovery/depletion model. Native transfer and free-generation gates must decide whether any altered kinetics are useful. A trainer may fit relative response decline and recovery, preserving the manifest's current live physics; no inference token ban or default physiology change follows from this isolated calculation.

A further reproducibility question remains: structural sprouting currently draws from process-global RNG. Native snapshot protects process-global state, but independent multi-organism interleaving may affect draws. Moving existing organisms to private streams would change source identity and requires an explicitly versioned migration/experiment; it is not silently imposed here.

## Verification

Native ordinary state parity against separate pristine source process:
- Real B=2, N=32 CorticalColumn, 10 mixed learning/frozen calls: `ed0dacaf3c0b5e0672254fd56809280ddefc814fb2ecd4770b3d224e787b9017` identical.
- HetSyn, six clock/learning calls: `db1a84986abd423bc827419c00d29ebe8d2c5c4d8e31c4ee0cce09dc5d78fa23` identical.
- Ordinary structural mutation: `da0b53819bc7a9fc736ccade42ddac8ace6ce2700c853734799578f1c8451bd6` identical; global RNG state `cec712c4824b940a77c45ea4b935a1161b47cd3591bb9035a08a018391d2b203` identical.

No full G3 validation, language quality, end-to-end speed claim or GPU execution.

Regression execution: **165 passed, 1 deselected** (the independently established Wave34 baseline telemetry assertion, not a Wave35 failure). All 18 new cases independently fail on pristine source and pass candidate. The final addition snapshots only direct 1D teaching arguments; the SHA parity runs above exercise the unchanged 2D ordinary path.
