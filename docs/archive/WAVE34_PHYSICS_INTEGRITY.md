# Wave34 — local physiology/credit admission and research

Base `9ff448f`. Scope: neuron, synapse, dendrite; no chemistry, global scheduler, G3 or checkpoint weights changed.

## Verified defect classes

1. **Orphan dendritic learning:** `reset_state` and `advance_idle` deliberately remove the previously measured somatic target while retaining zero-shaped caches. However, `learn(error=..., x_in=...)` interpreted those caches as a real physical frame; the nonzero baseline 0.45 term of the branch update changed `w_syn` even though no current measured event existed. Check for the actual preceding target receipt as well as cache existence, preserving the documented no-op behavior. Delayed apical-only teaching is separate and unchanged.
2. **Target alias and aborted dendritic step:** caller in-place modification of the input soma spike tensor changed the cached teaching error after the step. Copy the available event into the target latch. Validate input feature/batch shape and apical broadcast admission before reset or branch-voltage write; legitimate one-batch apical broadcasting is retained.
3. **Neuron admission:** malformed apical/inhibitory current can fail after basal voltage has changed, and shape broadcasting can silently expand neuron state beyond its physical batch. Validate shape and device before the write, preserving intentional broadcasts that produce exactly the original physical shape. Reject nonfinite modulation scalars and the two singular denominators (ACh −0.5 and histamine −0.4 with no explicit block); numeric formulas for ordinary inputs unchanged. This does not claim atomic rollback for arbitrary bad tensor values or downstream runtime errors.
4. **Synaptic admission:** a restored invalid time constant could decay tag/eligibility before the time constant was checked; invalid decay can corrupt a reservoir after traces changed. Precompute clock retention and validate decay/glutamine before mutation. Learning telemetry was committed before structural/batch/field admission, and legacy learning aged traces before rejecting invalid transmission-gate shapes. Defer these writes until preflight. Existing plasticity gate, decay ownership and frozen behavior remain intact.

## Research (read-only; no new default physiology)

- Rotter and Diesmann (1999), [Exact digital simulation of time-invariant linear systems](https://pubmed.ncbi.nlm.nih.gov/10592015/): matrix-exponential linear evolution is exact at frozen coefficients; this does not prove that the *coupled*, voltage-dependent, sequentially updated Ziwago model is exact.
- Hanuschkin et al. (2010), [A general and efficient method for incorporating precise spike times in globally time-driven simulations](https://pmc.ncbi.nlm.nih.gov/articles/PMC2965048/): precise retrospective crossing localization can be competitive with event-driven prediction. Recommend a separate read-only threshold-margin/refinement diagnostic, not new asynchronous semantics or altered RNG.
- Izhikevich (2007), [distal reward through STDP and dopamine](https://doi.org/10.1093/cercor/bhl152); Bellec et al. (2020), [e-prop](https://www.nature.com/articles/s41467-020-17236-y): local forward traces require a correctly aligned later learning signal. External training should compare local eligibility against exact frozen-trajectory BPTT and measured native finite interventions. Do not equate the current three-factor heuristic with exact e-prop.
- Wilting and Priesemann (2018), [subsampling-aware regression](https://www.nature.com/articles/s41467-018-04725-4): signed lag covariance in stationary windows can estimate reverberation under model assumptions. A live controller with packet losses, regime transitions and common drive must not use a single scalar as proof of criticality. Keep measured readiness and intervention response separate.

### Independent mathematical witness: frozen passive three-compartment splitting

Use voltages relative to rest, (v=[s,d,a]), starting at zero, no spikes/noise/chemistry/reset or learning. Fixed conductances (g_l=.05,g_d=.25,g_a=.05,g_{ff}=.08,g_{fb}=.04), (	au_d=10,	au_a=60,C=1). Matrix and drive are

```
A = [[-.35, .25, .05],
     [ .025, -.038, 0],
     [ .05/60, 0, -.14/60]]
b = [0, 70*.08/10, 70*.04/60]
```

FP64 reference is the first 3 elements of `matrix_exp(dt * [[A,b],[0,0]]) @ [v,1]`. Comparison: exact scalar relaxation of each dendrite with the old soma fixed, then exact scalar soma relaxation with the new dendrites fixed. This is the operator ordering of the passive part, **not an execution of native neuron.step**. Maximum coordinate errors (mV):

| Horizon | one split | 2 substeps | 4 substeps | 8 substeps |
|---:|---:|---:|---:|---:|
| 1 ms | 0.055108 | 0.028509 | 0.014494 | 0.007307 |
| 8 ms | 0.663790 | 0.479257 | 0.283209 | 0.153027 |
| 32 ms | 2.453474 | 0.990294 | 0.320575 | 0.286184 |

This shows why exact scalar steps do not prove exact coupled physics, and why variable dt must be investigated relative to its actual spike-threshold margins. These synthetic coefficients are not G3 measurements. A future bounded experiment should freeze the native conductance/state snapshot at each observed physical tick, compare sequential split vs matrix-exponential reference, record the absolute voltage error and signed pre-reset comparator margin, then validate any candidate with same-anchor restore and native outcome parity. No numerical "correction" applied to live runtime here.

## Verification

- All 21 of the new regression cases fail on a separately extracted pristine baseline and pass the revised native owners.
- Native control parity: separate processes using pristine and revised sources, fixed seed, two-batch 32-neuron CorticalColumn through ten alternating learning/evaluation ticks, complete exported state SHA `ed0dacaf3c0b5e0672254fd56809280ddefc814fb2ecd4770b3d224e787b9017` identical. Separate GenesisSynapse with HetSyn enabled through six clock/learning calls yielded identical `db1a84986abd423bc827419c00d29ebe8d2c5c4d8e31c4ee0cce09dc5d78fa23`.
- Broad selected test run: 105 passed, one pre-existing PDSR counter assertion (all-closed drives are silent, but telemetry is off). Independently reproduced that same failure at pristine 9ff448f. No production telemetry policy was changed.
- Remaining causal question: delayed column feedback extracts historical ring inputs but the broader dendritic update currently references live branch caches. Treat old-frame/current-frame pairing as an explicit research/ownership issue; do not silently infer missing historical branch states. Use physical tick receipts or a validated historical snapshot before changing delayed learning.

GPU, G3, full native integration, language improvement and runtime speed not verified.
