# Wave39 — staged FP32 dendritic credit and a reduced native voltage-state witness

Baseline `b61426432de6c59a54c5c2c787018db81c063d2b`. Native default equations unchanged; no GPU/G3, no checkpoint weights or official trainer modifications.

## Reproduced defects

- **Native dendritic local credit was not a master-precision boundary.** Reduced-precision input/error tensors mixed with FP32 branch state in the branch-local einsum, so the call could fail after already writing alpha and teaching telemetry. Ambient AMP could also round the B>1 contraction before durable FP32 updates. Widen FP16/BF16 inputs into the existing physical master dtype, isolate native FP32 learning from caller AMP, and preserve non-autocast arithmetic. Forward accepts widened reduced-precision events into the FP32 owner (including a changed batch size, where prior half reset could fail on the large bAP sentinel). External forward AMP is not globally disabled.
- **Staged dendritic update.** A NaN gate was silently promoted by Python min/max to a finite active gate; NaN or huge eta could corrupt weights. Nonfinite teaching inputs could leave partial weights/telemetry. Admit finite scalar parameters and coherent owner dtype/device, materialize all candidate tensors, check telemetry and candidate finiteness, then apply writes. This is not a general rollback across a larger caller's earlier state modifications.
- **Physical clocks and threshold shift.** Finite enormous elapsed time could overflow a clock tensor during/after branch mutation. Check against the owner's physical dtype before writes. Threshold shift validates the resulting threshold, rather than only the input shift. Existing finite ordinary values and distinct branch plateau/bAP timing retained.
- **Diagnostic read consolidation.** On the usual learning path with apical error, the old implementation read apical and somatic means and two update magnitudes separately. The revised path packs those reductions plus candidate validity bits into a single host read, preserving their FP32 values. This is a source-level synchronization-count reduction; GPU speed is not measured.

## Mathematical research: exact shared-voltage invariant, not shared plateaus

Current native `DendriticTree.step` computes a shared branch input (u_{b,k}) via the masked branch weights/cascade. Each physical neuron (i) in the column then receives the same target (hat v_{b,k}=60u_{b,k}-70) in the branch-voltage update:

```
v_next[b,i,k] = r * v[b,i,k] + (1-r) * target[b,k]
r = exp(-dt/10)
```

The native implementation materializes (r) as `1-lam` with `lam=1-exp(-dt/10)`, and uses its existing tensor multiply/add order. It never uses the per-neuron apical gate, threshold, bAP age or plateau to compute the next branch voltage; those signals instead affect the subsequent branch response. Idle decay toward −70 likewise shares a scalar retention.

This yields:
1. If all neuron rows of branch voltage are **byte-equal at an exact anchor**, the shared-row equality is invariant at each active/idle tick (same target and arithmetic per row).
2. In exact real arithmetic, differences between rows satisfy (v_i-v_j\mapsto e^{-dt/10}(v_i-v_j)), and a sequence of gaps multiplies their retention factors. An arbitrary restored nonuniform anchor must not be collapsed merely because differences become small.
3. Per-neuron plateau, threshold gating, alpha and output are **not** invariant and must remain distinct.

Actual CPU witness, `DendriticTree(N=64,D=128,K=7)`, B=3, fixed seed, 64 mixed active/idle calls, varied physical dt=.5/1/2/4 ms (idle 3 ms), randomized basal input, soma events and per-neuron apical voltage: maximum across-row branch-voltage difference exactly **0.0 mV**. Plateau rows differed on **59 of 64** steps. Thus the anchor-certified branch-voltage component has 21 unique values instead of 1344 (64× fewer for this component, not the whole organism). Injecting a 10mV row residual at a separate controlled anchor yielded 7.408184mV after 3ms vs analytical 7.408182mV, illustrating finite precision and why the same-stream equality certificate is required.

**External trainer proposal:** freeze the exact native component identity and anchor state hash. Check raw-byte row equality (including finite-state validity) before using a `[B,K]` shared branch-voltage representation, preserve original `[B,N,K]` reconstruction contract and all per-neuron plateaus/gates/alpha. For nonuniform anchors retain full state or explicitly model residual with a separately verified error bound; do not treat exponential convergence as exact equality. Compare the shared-state surrogate's output, physical branch receipt, threshold events and finite weight-response intervention against exact restored native trajectories. No default live storage change or new approximation is implemented.

## Primary sources and limitations

- Major et al. (2008), [Spatiotemporally graded NMDA spike/plateau potentials in basal dendrites](https://doi.org/10.1152/jn.00011.2008): dendritic threshold responses can be local and graded; the native shared voltage invariant is a property of Lane1's reduced model, **not** a biological claim that all neurons share dendritic voltage.
- Polsky et al. (2009), [Encoding and decoding bursts by NMDA spikes in basal dendrites](https://pmc.ncbi.nlm.nih.gov/articles/PMC3850222/): prior stimulation and NMDA dynamics contribute to burst processing, supporting preservation of local temporal traces and plateau state rather than a static dense replacement.
- Beniaguev et al. (2021), [Single cortical neurons as deep artificial neural networks](https://pubmed.ncbi.nlm.nih.gov/34380016/): supervised surrogate models can characterize a detailed neuron’s input/output dynamics. Use that approach only after native response equivalence, rather than assuming a deep architecture is intrinsically more faithful or more efficient.
- Sacramento et al. (2018), [Dendritic cortical microcircuits approximate backpropagation](https://proceedings.neurips.cc/paper/2018/hash/1dc3a89d0d440ba31729b0ba74b93a33-Abstract.html): local dendritic errors can approximate global learning in their specified model. This motivates an external trainer diagnostic comparing native branch-error responses with frozen-trace BPTT and finite interventions, not a claim that Lane1's current heuristic is that exact algorithm.

## Verification

- 238 targeted CPU tests passed, known PDSR counter case deselected. All 16 new cases independently fail pristine and pass revised; ambient AMP witnesses use B=2 genuine contractions (B=1 may reduce to elementwise arithmetic and previously happened to agree).
- Complete ordinary SHA parity in independent processes: real native 2×32 MoE (10 mixed routed physical ticks with HetSyn and 4 SOC calls) `298333afa60e416076db7839087a5de12493a5aaa2e3f5bbd9b45620e614cfc4`; standalone B2, N4, D8, deep 7-branch owner through ten forward/learning/apical-gate cycles `30df8271aa85148ab2614d7884281566d4125c8c5fd345f9cf2cc8427b62b496`; controller `27aa043a5224d4e7ffa08f3163bbe3ecbfab041790079e544b9924436bfff111`. All exact against base.
- No native G3 validation or language performance claim. Optional reduced-state proof must be run on the intended anchor before any external optimization.

Final targeted ordinary/centered/native dendritic rerun after scalar packing: 28 passed; the three ordinary hashes above reverified exactly.

Independent CPU mixed-precision numeric study: N=8/D=16/K=7/B=4, 64 ordinary FP32 step calls followed by credit learning with or without ambient autocast (eta=.04). Maximum final tensor-coordinate difference from the same-source FP32 reference:

| Source / AMP | alpha | branch w_syn | apical gate | branch voltage | plateau |
|---|---:|---:|---:|---:|---:|
| pristine FP16 | 2.38419e-7 | 3.63588e-6 | 0 | 6.86646e-5 mV | 0 |
| pristine BF16 | 5.96046e-7 | 2.20537e-5 | 0 | 8.77380e-4 mV | 0 |
| revised FP16 | 0 | 0 | 0 | 0 | 0 |
| revised BF16 | 0 | 0 | 0 | 0 | 0 |

Only local learning was run inside the external AMP region; no claim that an entire AMP forward is bit-identical. An exploratory CPU timing run showed large repetition-to-repetition variability under concurrent work; do not infer a CPU/GPU speedup. Staging and scalar packing are primarily integrity and synchronization-boundary changes.

Final historical delayed-dendritic, optional compact receipts, prediction provenance and Wave39 fixture rerun: **44 passed**.
