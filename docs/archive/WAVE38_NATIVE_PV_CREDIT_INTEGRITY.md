# Wave38 — paired native inhibitory credit and physical prediction admission

Pinned base `6a7390794a336a9ba889dcb72b88261a53503225`. Changes concern the active native owner; no legacy rule reparameterization, no GPU/G3 or checkpoint weight changes.

## Reproduced defects

### 1. Native PV correlation across independent batch examples

The real `CorticalColumn.step` computes per-example PV drive `pyr_s @ w_pv`, feeds the sample's PV conductance into the actual soma pathway with sample-specific k-WTA targets, then used a product of *batch means* for inhibitory plasticity. This is inconsistent with the documented local correlation rule and can assign positive correlation across examples that never co-occurred.

For B>1, pair each sample's clamped PV drive with its own preceding pyramidal firing error, then average the outer products. This is the average of the existing B=1 correlation rule; clamping each sample before the reduction is intentional. B=1 retains the exact original order. The new matmul respects the FP32 physical owner even under an external autocast region. No additional learning rule, delayed eligibility, k-WTA policy or inhibition active-set policy is introduced.

**Actual native witness:** real externally-clocked 8-neuron/2-PV CorticalColumn whose only PV0 drive is pyramidal neuron 0. Previous spikes are [1,0,…] in example A and [0,1,…] in example B. PV0 receives drive exclusively from A; pyramidal target1 spikes exclusively in B. Fixed initial PV weights .5, rho=.03, f_mod=1; measure actual post-step change:

| owner / batch | coactive contact PV0→pyr0 | opposite-example PV0→pyr1 |
|---|---:|---:|
| pristine B=1 | +.001455009 | −.0000450015 |
| revised B=1 | +.001455009 | −.0000450015 |
| pristine B=2 | +.000352502 | +.000352502 |
| revised B=2 | +.000727475 | −.0000225008 |

The old estimator strengthened a contact based on an opposite-example spike; the new one removes the false positive correlation, retaining the homeostatic baseline term. This is a CPU fixture with externally clocked owner, not evidence that G3 runs with B>1 or that language metrics improved.

### 2. Invalid physical prediction scales and control admission

- `USNeuronPool.step` previously admitted any finite positive phi_max, although the physical teaching rate is materialized in a tensor then normalized by that same scalar. A scale of 1e−300 yielded rates exactly zero and local errors NaN; 1e300 yielded infinite rates and NaN error, after physical state had advanced. Reject unrepresentable scale in the physical rate dtype before mutation. Reject nonfinite or negative beta and refractory interval likewise. Typical native values retain their arithmetic.
- Native column gain f_mod or vip_mod = 1e300 was finite in Python but overflowed earlier PV/VIP/SST physical arithmetic before the downstream Wave36 local-synapse gain check could run. Reject unrepresentable existing scalar controls at column admission, reusing the existing single host conversion. This is a scalar guard, not general rollback or a certificate for every possible product of extreme tensor values.

## Mathematical research: covariance counterfactual for batch credit

Let P be B×Npv per-example clamped presynaptic drive and S be B×Npost preceding spike indicators. For drive values whose clamp is inactive, the difference between the corrected and old correlation estimators is exactly

```
D = (Pᵀ(S−rho))/B − mean(P)ᵀ(mean(S)−rho)
  = (P−1 mean(P))ᵀ (S−1 mean(S))/B.
rank(D) ≤ min(B−1, Npv, Npost).
```

The target-rate scalar cancels from the difference. When the drive clamp is active, the corrected rule additionally averages clipped *per-example* drive, consistent with the original B=1 policy; the bare covariance identity then compares against a mean of individually clipped drives rather than the old clamp-of-mean approximation.

In the fixture, opposite-example covariance is −.25, so the change in predicted PV weight update is −.000375 at gain .0015. The coactive contact has covariance +.25. For B=1 the centered matrices vanish; the original single-example operation is conserved exactly.

**Proposed external batch-audit diagnostic:** compute the Frobenius or operator norm of this covariance residual and the number of inhibitory update sign disagreements across fixed independent episodes. Pair it with per-example physical receipt identities (seed, episode, tick). The rank bound makes an inexpensive low-rank SVD witness possible without materializing another Npv×Npost matrix for large populations: apply the factors in the centered B×B Gram geometry. Compare actual paired and intentionally permuted post samples, holding all physical state constant; report cancellation, signs, downstream inhibitory current and target-rate shift. This can reveal other cross-sample correlations without changing existing live training policy.

## Primary studies for a next read-only measurement

- D'Amour & Froemke (2015), [Inhibitory and excitatory spike-timing-dependent plasticity in auditory cortex](https://pmc.ncbi.nlm.nih.gov/articles/PMC4409545/): inhibitory and excitatory paired activity jointly shapes the measured E/I response. Motivates aligning events, not treating a cross-sample mean as physical coactivation.
- Maffei et al. (2006), [Potentiation of cortical inhibition by visual deprivation](https://www.nature.com/articles/nature05079): specific local inhibitory pathways can change independently of excitatory connections. Separate measured PV perisomatic and SST apical responses; avoid interpreting the model's correlation rule as universal.
- Froemke et al. (2007), [A synaptic memory trace for cortical receptive field plasticity](https://www.nature.com/articles/nature06289): stimulus-coupled disinhibition and subsequent activity-dependent rebalancing have different time courses. A native delayed conductance study could compare response precision and E/I balance over actual same-anchor physical ticks.
- Clopath et al. (2010), [Connectivity reflects coding: voltage-based STDP with homeostasis](https://www.nature.com/articles/nn.2479): explicitly timed voltage/activity terms can distinguish different input correlation patterns. This supports a paired trace diagnostic, not activation of an unverified new biological rule.

The existing active PV owner is a local correlation-based homeostatic heuristic, not validated temporal Vogels STDP. k-WTA target participation and SST's shared pooled state are separate scientific questions; neither is changed here.

## Verification

- 208 broader targeted CPU tests passed, one independently known PDSR counter test deselected; then final scalar-admission fixture tests ran separately.
- Seven new defect cases fail pinned pristine and pass revised; one B=1 control passes both.
- Complete ordinary externally-clocked SHA parity in independent processes: real native 2×32 MoE with 10 alternating routed learning/frozen physical ticks, optional HetSyn, and 4 SOC calls `298333afa60e416076db7839087a5de12493a5aaa2e3f5bbd9b45620e614cfc4`; external synapse six clock/learning calls `f1a650eb1574499118fc135633d35aedfc8e99df95962283d150e95d82338349`; controller `27aa043a5224d4e7ffa08f3163bbe3ecbfab041790079e544b9924436bfff111`. All exact against base.
- No native G3 validation, GPU performance, biological parameter calibration, or language improvement claim.

Final targeted Wave38 plus native column regression rerun: **14 passed**, including both oversized-gain admissions.
