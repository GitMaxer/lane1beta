# Wave35 — stable trainer probabilities and family-level ResponseTwin screening

Base 179baf4829ecf7534af869e1781efa995bdfff88. External math and offline diagnostics only. No native learning rule, checkpoint, G3/GPU, in-flight Wave27 script, physical architecture or generation behavior modified.

## Reproduced defects

The fused raw + temperature CE path `trace_dual_ce.dual_temperature_ce` used absolute logsumexp independently of Wave34 bulk CE. At equal raw logits (1e20, 1e20, 1e20), x=[1], target column 1, scale=3, raw weight=.5, chunk=2, the pre-patch loss was 0 and grad_W=[2,0,2]. Correct loss is log(3), grad_W=[2/3,-4/3,2/3]. The direct captured-feature minibatch path `fit_external_readout`, on equal source weight columns W=[1,1,1], x=[1e20], learning rate 1e-20, gave loss 0 and candidate W≈[0,1,0] rather than log(3) and [2/3,5/3,2/3]. These are reproduced external software failures, not evidence that the actual G3 ever has such logits.

For finite raw logits, retain raw maximum m and centered partitions l_r=log sum exp(z_j-m), l_s=log sum exp(s(z_j-m)). Temperature is applied **after** centering. With target y and raw mix r,

L = r[l_r - (z_y-m)] + (1-r)[l_s - s(z_y-m)],
grad_j = r p_r(j) + (1-r)s p_s(j) - [r+(1-r)s]1[j=y].

Merge blocks with updated raw max m' and scaled shifts s(m-m'). Raw-only and scale-only endpoints skip unused terms. A scaled-only temperature shrink uses an equivalent difference of scaled operands only if raw subtraction overflows; this is not a claim of exact floating-point reassociation. Active temperatures outside the normal working-dtype range are rejected. Finite logits with unrepresentable requested loss fail closed. Native score scaling is not introduced. Raw role hard-negative penalty now forms score difference before adding margin, so equal large logits do not erase the requested margin. The pre-existing FP32 role objective uses the corrected scale-only fused CE; its explicit FP32 contract remains, while the fused function preserves FP64 when either operand does. Raw/scaled metrics similarly center temperature differences before normalization. Direct readout fit disables caller autocast for the real decoder transform and optimization GEMMs, preserving its documented FP32 contract. No performance gain or bitwise gradient parity is claimed.

Related primary algorithm: Milakov & Gimelshein, Online normalizer calculation for softmax (2018), https://arxiv.org/abs/1805.02867 . Wave34 fixed other CE routes, not these additional paths.

## New trainer research: ResponseTwin finite-grid statistical envelope

Physics-aware training (Wright et al. Nature 2022, https://www.nature.com/articles/s41586-021-04223-6) combines actual physical forward outputs with approximated gradients. For Lane1, mass optimization may remain external, but occasional exact native forward responses are necessary to verify the response model. Standard surrogate gradients are approximations to spike dynamics, not evidence of exact transferred credit (Neftci, Mostafa & Zenke 2019, https://arxiv.org/abs/1901.09948). For the discontinuous SNN especially, fitting native logits alone is insufficient to guarantee that the twin predicts the *change* after a slot intervention.

The new offline `tools/probes/response_twin_envelope.py` calibrates a simultaneous predictive error envelope for a **fixed** candidate grid. Under exchangeability of independent trajectory/semantic families conditional on the fitted twin, with predeclared candidate grid K and metrics M, use per-family normalized score

S_i = max_{k∈K,m∈M} |actual_i(k,m)-predicted_i(k,m)| / scale_m.

Scales, twin weights and candidate IDs must be fixed from training, before calibration. Choose k*=ceil((n+1)(1-alpha)), and radius q equal to that sorted calibration-family score (if k*>n, no finite radius). A new exchangeable family receives a simultaneous box predicted±q*scale, with marginal family coverage of at least k*/(n+1) under the stated assumptions. Ties are conservative. The max includes all fixed candidates and metrics, not all tokens treated as independent samples. This permits later screening among the already fixed grid on predicted margin/retention bounds without falsely interpreting selection of the best surrogate estimate as evidence; newly optimized directions require new independent validation.

Example: 9 calibration families, alpha=.1, two fixed candidates and two metrics, one scale=2. Radius .9 in normalized units ensures the protected metric band width 1.8; 2/3 constructed reserve families fall within the box (observational only). Altering reserve outcomes leaves radius and interval unchanged. With n=8 this risk level cannot supply a finite distribution-free band, so the diagnostic abstains. For alpha=.05, at least 19 independent calibration families are necessary merely for a finite band; this is not a power/quality guarantee.

Provenance is caller declared and hashes pinned for exact organism anchor, native protocol, fitted surrogate. Candidate/metric IDs and train/calibration/reserve families must be distinct as appropriate; missing native grid observations fail closed, not imputed. Bounds are floating arithmetic, not interval certificates. Conditional coverage for every family, changed source state, adaptive calibration reuse, online nonstationary physics or unobserved evidence are NOT guaranteed. The tool does not fit the twin, select a release, approve a candidate, or suggest bypassing the actual native gate.

### Proposed bounded native research sequence

1. Same exact anchor and restored state per trial; pin actual post-axis features, zones, routing, prefix protocol, physical ticks, capture receipts; record target content margin (non-EOS), EOS margin, protected task drift and all-zone corridors. Separate free-prefix trajectories from teacher forcing, never infer equivalence.
2. On training-only families, acquire small paired ±h and ±h/2 native slot responses. Fit predicted feature/logit *differences*, not merely static reconstruction. Compare odd response slopes and even second differences across the two radii to detect threshold jumps; do not assume differentiability at a spike threshold. A reduced model with a good value fit can still have wrong direction or causal sign.
3. Choose a **small grid** of frozen response directions from training (including zero control, separate Cortex/Mesh/decoder arms, matched joint interaction arm). Optimize externally. Independent calibration families evaluate the whole predeclared grid, each under exact rollback. Compute family envelope. Allocate scarce native test budget to candidates whose lower content-margin bound improves while upper protected-drift bound remains within policy; if no finite robust envelope, do not claim readiness.
4. Reserve families provide actual native free generation, teacher-forced attribution, full-vocabulary competitors, first-tick compatibility, all-zone warmup and retention/plasticity tests. Record abstentions/no event; report native cost vs external-only cost. Recalibrate on a new disjoint cohort if anchor, protocol or candidate set changes.

Primary calibration work: Lei et al., Distribution-Free Predictive Inference For Regression, https://arxiv.org/abs/1604.04173 . For a distinct future expected-risk formulation (not implemented): Angelopoulos et al., Conformal Risk Control, ICLR 2024, https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html . Distributed alignment search (Geiger et al., https://proceedings.mlr.press/v236/geiger24a) motivates separate causal role-intervention tests after alignment learned on training only. An observational response envelope neither proves role causality nor licenses patching unvalidated internal live state.

## Verification

80/80 focused CPU tests passed before the additional ResponseTwin suite. Tests include original dense FP64 fused gradients, direct actual small SLL readout with real decoder projection and CPU autocast, Wave34 earlier objective/geometry tests, and new common-offset/large-temperature/endpoint/role-margin controls. Final expanded suite 99/99 CPU PASS (92.81 seconds), including existing Wave14 native exact capture and free-generation ablation tests. The earlier concurrent source-edit run rejected a changed runtime-source identity during native anchor verification (state SHA remained exact); rerun with fixed source passed. No native G3 response, language restoration, transfer, GPU throughput, or exchangeability claim.
