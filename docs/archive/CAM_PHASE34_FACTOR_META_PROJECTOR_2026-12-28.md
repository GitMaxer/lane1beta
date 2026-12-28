# CAM Phase XXXIV — Actual native SLL factorized fast/slow metaplastic projector

Research only, parent 4074e6aa1be8555ad4063cf92dd4b57cf06b1ee1. This is native local training credit treatment, not an external optimizer/BPTT, replayed target at inference, or synthetic update simulation.

## Scientific rationale

- [Benna & Fusi, computational principles of synaptic memory consolidation](https://www.nature.com/articles/nn.4401) (Nature Neuroscience 2016): interactions across fast and slow synaptic variables mitigate overwriting.
- [Context selectivity with dynamic availability](https://doi.org/10.1016/j.neunet.2025.107728) (Barry/Gerstner/Bellec, Neural Networks 2025): local context selectivity and neuron-wide plasticity availability.
- [Astrocyte-gated multi-timescale plasticity](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2025.1768235/full) (2025): slow activity-dependent gate for local eligibility. [Two-factor synaptic plasticity during bursts](https://academic.oup.com/pnasnexus/article/5/7/pgag213/8706865) (PNAS Nexus 2026) and [BTSP review](https://www.nature.com/articles/s41593-026-02214-2) (Nature Neuroscience 2026) motivate stability/plasticity mechanisms without asserting biological simulation equivalence.
- [Intel Loihi 2 continual learning](https://arxiv.org/abs/2511.01553) (preprint), [BrainTrace](https://www.nature.com/articles/s41467-026-68453-w) (Nature Communications 2026): local update and factorized trace-memory scaling.
- [Bayesian continual learning and forgetting](https://www.nature.com/articles/s41467-025-64601-w) stresses avoiding both inability to forget and catastrophic forgetting. Our experiment explicitly tests both old and newly trained tasks.

## Mechanism

Actual SLL prediction, owned forward receipt, current local full-vocabulary error, native local transpose to cortical/mesh credit, and all other native neural update paths unchanged. Only the actual projector step is treated after those reads. Use four FP32 local persistent vectors (feature fast/slow and target column fast/slow), not a whole synaptic importance matrix or old labeled samples. Observed input activation squared relative to its maximum; actual training target column one-hot. For elapsed physical event ticks Δ, update fast F←exp(-Δ/τ_f)F+(1-exp(-Δ/τ_f))input, slow S←exp(-Δ/τ_s)S+(1-exp(-Δ/τ_s))F. τ_f=32, τ_s=256 physical ticks; update only actual eventful projector updates. Per-feature and token slow variables normalized by their observed peaks, local availability A_ij=1/(1+λ S_i S_j), λ=4, applied only to negative competing-token credit. Positive teacher update unchanged in structured arms. No labels passed to inference. Actual request norm ≤ native request; strict same physical schedule, no forced fake events. Four vectors store 4376 actual persistent FP32 bytes per tiny owner (not full-model RAM). Source-bound small CPU fixture, no dense importance matrix; bounded transient matrices used in experimental calculation, no training-memory or speed improvement claim.

Four arms: observe (identical original native update and state observation); factorized availability; uniform same per-event structured requested norm but spatially uniform scaling; column-only availability. All start with same actual previous training and same observed online state. Old observation-only native training compared to ordinary old training: normalized complete neural/runtime data match; exclude only added four-vector state, process-local apical cache identity/version stamp, and actual wall-clock `observed_at` bookkeeping in language records. This is not a claim of identical external timestamps. Exact runtime restoration within each arm and source digest verified.

## Results: no superiority established

Three actual native seeded tiny Flat owners; 130 common old eventful projector updates. After old learning, same new curriculum/actual yoked physical schedule (674 training ticks per arm across the three seeds). Actual eventful updates differ because physical input does not guarantee same mesh event outcome. Independent audit reconstructs every actual FP32 local update from recorded source vectors/errors/gain, both EMA vectors and projector before/after hashes. 670 actual treatment update events total; actual measured applied update budgets met.

| Arm | Eventful updates | Sum actual projector step norms | Old full-vocab conditional correct /72 | Old free correct /24 | New conditional correct /102 | Fresh conditional correct /66 | Fresh free correct /24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Observe/native |168|86.7997|31|2|48|25|1|
| Factorized |166|82.1085|30|1|49|26|2|
| Uniform norm control |169|84.2851|32|3|46|25|1|
| Column-only |167|78.3301|28|0|40|24|0|

Common old free before new learning: 4/24 correct; **all four original correctly generated old cases were lost in every arm** (some other old cases became newly correct). Mean old common-eventful margin change: native −.34456; factorized −.33108; uniform −.32748; column −.64927. Factorized slightly reduces net margin loss and total update norm, but **uniform control retains more old free cases**; no evidence for superiority of structured metaplasticity. Column-only sacrifices both old retention and new availability (changed event counts). New/fresh gains factorized are only one conditional target each, no robust claim. All arms zero both-correct free fork pairs in old/new/fresh. Factorized state and math verified, not promoted as a proven continual learning improvement. Refine via event-specific correctness/novelty and explicit old-knowledge retention tests, not blanket freezing. No G3, GPU, general language learning or production claim.

## Artifacts

- `cam_phase34_meta_projector_2026-12-28.json.gz`: raw actual matched training and evaluation arrays, SHA256 `4cae3708129592ba0d5254b854ecd5cd55669b3e223995838564f4ef48a014a3`.
- `cam_phase34_meta_projector_audit_2026-12-28.json`: independent actual FP32 projector and trace reconstruction SHA256 `2ce85f2e58a222e6f939f6e297ffd58dffbbe9362d11621ad7450d86f15d2561`.
- Runtime source SHA256 `5c756afd75c059319ad5c16fb87dfd38d18adec947407360363d250a5bb0538d`.
- Reproduce `python -m tools.probes.cam_native_phase34 --out /tmp/phase34.json`; `python -m tools.probes.cam_phase34_audit --input /tmp/phase34.json --out /tmp/phase34audit.json`.

## Regression gates
- CPU contracts + all CAM tests: **3291 passed**, 8 skipped, 15 subtests passed (310.26 s).
- NightLab/native generation: **1007 passed** (79.64 s).
