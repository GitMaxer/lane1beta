# CAM Phase XXXVI — Actual native mistake-memory projector gating

Research only, parent d5c5b7d1efab32571e7c200bf2fdb6516f836c5d. Motivation: XXXIV's broad slow/fast protection did not beat uniform norm control and lost old cases. Here test whether actual local supervised mistakes can govern whether to spend a projector update, without freezing the rest of the cortex.

## Scientific rationale

- [Mistake gating leads to energy and memory efficient continual learning](https://pubmed.ncbi.nlm.nih.gov/43057301/) (Pache & van Rossum, 2026; [preprint](https://arxiv.org/abs/2604.14336)): current and remembered errors can gate expensive plasticity. This experiment gates **only** native SLL projector writes, not full cortical/physiological energy; no claim to reproduce authors' benchmark or their reported savings.
- [Astrocyte-gated multi-timescale plasticity](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2025.1768235/full) and [Bayesian continual learning and forgetting](https://www.nature.com/articles/s41467-025-64601-w): stability/adaptation tradeoff. [Procedural replay independent of hippocampus](https://www.nature.com/articles/s41593-026-02362-5) (Nature Neuroscience 2026) motivates studying separate local cortical learning and replay paths.
- [Provable effects of data replay in continual learning](https://proceedings.mlr.press/v300/ding26b.html) (AISTATS 2026): replay affects feature learning; upcoming work distinguishes historical readout-only replay from physical native learning.

## Actual mechanism and controls

Scoped native SLL local projector update after actual forward/transpose, teacher target and native event receipt match actual supervised manifest. Other mesh, apical, router, dendritic and temporal encoder credit remains native, all physical clocks unchanged. Context history keyed by observed declared input sequence and legal prefix (no target in key), bounded ≤512 entries, typed live owner ledger. A conflicting legal target for identical context is flagged, always eligible. For current full-vocabulary target margin m=z_y−max_{j≠y}z_j, immediate need = wrong winner OR m<0.20 OR contested. Historical trace h_k←max(exp(−Δt/512)h_k,1[wrong]) with actual physical tick Δt. Memorized gate additionally writes if prior decayed h_k>0.25. It does not expose target to inference. Native update or exact no-write; skip statistics only projector. Explicit old actual observation-only history initializes owner, repeated new training presentations expose prior mistakes, no test-data calibration.

All arms share same old training and native new data with two repetitions, actual yoked physical schedule:
1. Observe/native writes (also computes counterfactual mistake-gate history).
2. Immediate mistake-only.
3. Memorized mistake.
4. Yoked sham: random predetermined skip slots using actual **training-only observe** would-memorized-skip counts separately for EOS/content. No current outcome dependence. Actual eventful updates may differ despite matched physical exposure, so actual skips reported (not falsely equal).

## Results

Three actual native tiny seeded Flat owners; 130 common old eventful projector updates, 1292 actual physical new training ticks per arm across seeds. Independent audit reconstructs all actual rounded projector writes or skips, error decisions, context traces from actual recorded logits/read/error/gain; no synthetic update substitution. 1376 actual new eventful local attempts, 1059 actual new projector writes.

| Arm | Actual eventful attempts | Projector writes | Skips | Old free correct /24 | Old conditional correct /72 | New conditional correct /102 | Fresh conditional correct /66 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Observe/native |342|342|0|4|33|39|24|
| Immediate |346|219|127 (36.71%)|0|27|38|23|
| Memorized |343|246|97 (28.28%)|4|34|40|21|
| Yoked sham |345|252|93 (26.96%)|7|46|48|24|

Memorized vs immediate: previously remembered mistakes add 23 actual required updates despite otherwise eligible skip in memorized arm, and improve old free from0→4. Memorized preserves same total old correct count as native (both lose one original and gain one different correct case), slightly improves old/new conditional counts, but worsens fresh conditional. Its total actual projector-step norm165.223→132.758 (19.65% less summed norm, not energy measurement), skips28.28% actual local write opportunities. **Yoked sham outperforms both memorized and immediate gates in old and new conditional and old free metrics**, while skipping similar fraction. This does not establish error-memory-specific superiority. In all four arms zero both-correct free fork pairs old/new/fresh. Means of common eventful old margins relative to pre-new: native −.07281, immediate −.19253, memorized −.05945, sham +.20049. Genuine measured stability/computation tradeoff but not a proven language improvement, not promoted as production. The result motivates testing actual separate historical event replay, current-representation drift and other local selection criteria instead of blanket mistake suppression.

All treatment actual projector writes preserve native operator; actual skipped rows produce exactly zero projector delta. Physiology/native local other credit still active, so reduction in projector write count does **not** imply whole-system power/speed savings. Tiny CPU only, not G3, GPU, external language model or generalized speech.

## Artifacts

- `cam_phase36_mistake_projector_2026-12-28.json.gz`: raw actual native training/eval and source arrays SHA256 `ebacc15c650d52e0d1422c6097a8dfe09cadcf4b0e71ac14cac11f82ab8c07d7`.
- `cam_phase36_mistake_projector_audit_2026-12-28.json`: independent rounded projector/trace audit SHA256 `ca39273bda45bc243b2d4bf464ebcd7d12c49c4e4aba70933197a8505faa1325`.
- Runtime source SHA256 `214d89764b4dccd463b092b4567f100a40a0d75adc55707c07af98b212fcb2ed`.
- Reproduce `python -m tools.probes.cam_native_phase36 --out /tmp/phase36.json`; `python -m tools.probes.cam_phase36_audit --input /tmp/phase36.json --out /tmp/phase36audit.json`.

## Regression gates
- CPU contracts + all CAM tests: **3299 passed**, 8 skipped, 15 subtests passed (313.54 s).
- NightLab/native generation: **1007 passed** (81.88 s).
