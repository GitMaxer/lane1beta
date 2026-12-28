# CAM LII: paired native representation drift alignment
**Geometric improvement verified; language efficacy mixed, default off.**

Actual native decoder-input features are observed at two exact runtime anchors (after old native learning and after matched new native learning). The calibration prompts are independent target-free lexical permutations with prespecified input prefixes, no old/new answer labels or evaluation targets in the fit. Group split fixed by whole prompt: eight fit, four dev, four independent geometric test; actual native conditional distributions, native dot-product hash and physical tick receipts verified at each event. Eventless observations excluded from paired fit rather than replaced. Every observation transaction restores its exact native anchor.

Fit residual low-rank map on matched current feature coordinates:
`A=(XX^T + .1*mean_i||x_i||² I)^(-1)(Y-X)`,
`T(x)=x+xX^T A` with residual capped at 0.5||x||. Fit the reverse map separately. Gate admits only if held-out dev normalized squared geometry error improves by at least 2% in both directions and round-trip error is below forward identity error. Independent test geometry is not used for fitting or gate admission. The derived vectors are explicitly not physical observations. Replay uses fixed unique actual history IDs, identical order/budget, native local readout-only SGD, no Mesh eligibility or physical tick invented. The optional aligned diagnostic bypasses the held-out gate only on explicit disposable study; all three seeds passed the actual gate so diagnostic and guarded arms are identical.

## Results
Fresh seeds 223/227/229; 768 actual paired-observation physical ticks across the two anchors (excluding quiet-settle ticks). Eventful matched fit/dev/test rows: 24/12/12, 21/11/10, 23/12/12 (total 68/35/34). Actual historical event owner retained unchanged. 48 actual source readout writes per replay arm across three seeds (144 total), no extra physical ticks or Mesh credit.

|Seed|Dev identity → aligned|Dev reduction|Independent test identity → aligned|Test reduction|
|---:|---|---:|---|---:|
|223|.165990→.060081|63.80%|.306807→.115339|62.41%|
|227|.240961→.091697|61.95%|.461861→.180268|60.97%|
|229|.186334→.063636|65.85%|.346041→.127061|63.28%|

Forward map accounted tensor bytes 198,144/173,376/189,888; reverse is equally sized and used only for the dev gate. No global memory/compute improvement claim.

| Actual conditional correct | No replay | Raw historical replay | Aligned guarded |
|---|---:|---:|---:|
|Old (/72)|42|39|38|
|New train probe (/102)|55|49|47|
|Fresh (/66)|30|29|32|

Free correct old/new/fresh: no replay 5/6/0, raw 5/4/1, aligned 5/5/2. Aligned one both-correct new fork pair (seed229), raw zero, no-replay one. The aligned representation transport substantially improves independent geometry, and fresh conditional/free counts modestly improve here, **but old/new language outcomes are worse than no replay and raw on conditional positions**. Do not promote as generalized learning improvement.

Independent audit reconstructs all paired target-free observations, source hashes and feature bytes, dual fit and held-out gates, derived input SHA, exact native W after each local write, no new physical ticks and protected native owner identity.
Source SHA 9c70cade4b4db9491a44d1833608c48008e288e7e5782565a2c9f07ae64e3fc2; [raw gzip JSON](cam_phase52_native_drift_alignment_2026-12-28.json.gz) SHA 70b356f96120194817d53d81e17fde4bd90a54d2c526f349098f27a37ce95d71; [audit](cam_phase52_native_drift_alignment_audit_2026-12-28.json) SHA 8a26f77df29ae048f4dcaa56e7d5a2fecd1d8aa9381a4e6dadace394adc0061e. Unit6 passed.

## Research
- [ICLR 2026 bidirectional alignment with cycle consistency](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c1e16692b361782abafe936bd7ac2d75-Abstract-Conference.html): bidirectional validation motivation, no claim of reproducing the paper's training mechanism.
- [Learnable drift compensation](https://arxiv.org/abs/2407.08536), [CVPR adversarial drift compensation](https://openaccess.thecvf.com/content/CVPR2024/papers/Goswami_Resurrecting_Old_Classes_with_New_Data_for_Exemplar-Free_Continual_Learning_CVPR_2024_paper.pdf), [Drift and Dependence, 2026](https://arxiv.org/abs/2608.11690): historic representation mismatch and limits.
- [CoLLAs replay and gradient alignment, 2026](https://proceedings.mlr.press/v330/abbes26a.html): motivates controlled downstream learning comparison.

G3_tested=false; release_permitted=false.

Local CPU contract: 3341 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
