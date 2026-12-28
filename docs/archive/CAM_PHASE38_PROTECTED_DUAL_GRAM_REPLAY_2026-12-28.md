# CAM Phase XXXVIII — Protected dual-Gram historical readout correction

Research only, parent cc29e0ae6db9108a0396d7c731f7c1c841bbe041. Phase XXXVII's native historical CE replay improved some live conditional positions but changed current readout weights. Test a separate local algebraic option that explicitly nulls interference with actually observed new training features.

## Research rationale

- [Learning in the Null Space: Small Singular Values for Continual Learning](https://proceedings.mlr.press/v328/pham26a.html) (2026), [SplitLoRA gradient-space splitting](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5035a409f5798e188079e236f437e522-Abstract-Conference.html) (ICLR 2026), and [Quantized Gradient Projection Memory](https://proceedings.iclr.cc/paper_files/paper/2026/hash/24e8b46430df965674221665816a4964-Abstract-Conference.html) (ICLR 2026) motivate preserving activation subspaces and measuring the stability/plasticity cost. No global gradient projection, LoRA or external optimizer installed here.
- [Spectral Collapse Drives Loss of Plasticity in Deep Continual Learning](https://proceedings.mlr.press/v306/prakash26b.html) (ICML 2026) motivates monitoring the available update span rather than claiming orthogonalization automatically improves learning.

## Actual mechanism

From actual old event bank X and actual new supervised training receipt feature matrix N, obtain right-singular basis Q of N above 1e-7 relative tolerance. Protected old rows Z=X−(XQ)Qᵀ. With current W and actual historical target indices, define E=onehot−softmax(XW). Local ridge correction

```
D = Zᵀ(ZZᵀ+0.15 I)⁻¹E,    W' = FP32(W + min(1,1/||D||F) D).
```

This is a local dual-Gram residual solve, not BPTT, a true global Newton update, or native physical replay. One explicit atomic projector copy, no increase in native learn_batch counter, no physical ticks. Exact idle disposable owner, current new training W/end ledger SHA and native event receipt, unchanged architecture/vocabulary/source and historical bank. Measured rounded FP32 logits constrained on actual stored N; no assertion that arbitrary current or fresh live features are protected. Other owner state exact. Raw Gram, protected, and deterministic random same-rank sham compare at identical radius cap 1. Native error-priority 16 sequential readout writes and no-replay baseline are distinct update budgets, not falsely matched.

## Results

Three actual native tiny Flat owners, 130 historical features, 115/115/112 observed new events respectively. Full actual new physical matched exposure and independent old/new/fresh evaluation; independently reconstructed local solves, resulting W SHA and FP32 drift. All Gram arms rounded norm ≈1. Actual protected ranks 115/115/112; old projected feature norm fraction **0.213 average** versus sham 0.870, demonstrating large overlap between old and new trace subspaces.

| Treatment | Historical correct /130 | Historical mean CE | Max drift on observed new logits | Live old conditional /72 | Live new conditional /102 | Fresh conditional /66 |
|---|---:|---:|---:|---:|---:|---:|
| No replay |94|1.37973|0|33|39|24|
| Native error (16 sequential writes/owner) |104|1.26299|not bounded here|38|43|26|
| Raw Gram |98|1.26525|.236958|32|38|24|
| Protected Gram |96|1.33206|**2.3842e−6**|33|39|24|
| Random same-rank sham |98|1.27554|.223779|32|38|24|

Protection works numerically on actual observed new features (drift less than 1e-5), while only 2 more historical features become correct and current live conditional outcomes unchanged vs no-replay. All three Gram modes retain same aggregate live free correct counts as no replay (old4/24, new2/36, fresh2/24); native error has old5/24, new3/36, fresh1/24. All both-correct pairs zero. Strong interference prevention is **not** a demonstrated learning/retention gain. Full subspace protection removes much of available old signal, and native historical error replay remains better in this comparison. The atomic solver and 16 native writes have different computational costs; no throughput claim. Need selective soft protection and genuine drift-aligned old/new features, not blanket freezing. No G3, GPU, production or general speech claim.

## Artifacts

- `cam_phase38_protected_replay_2026-12-28.json.gz`: raw actual native training/readout/eval SHA256 `83e6d3d22ba9211fc5f85dfd9ddfdb3476a29fd4a0f532dcf3932d2f15638578`.
- `cam_phase38_protected_replay_audit_2026-12-28.json`: independent actual source/solve verification SHA256 `a59ca87d5fa1e2a32a6958aa2f2601a340e87954b0b404c2f7fdeb180ea55d4c`.
- Runtime source SHA256 `920ed9e8e1491c20779415de7de325f787a36d0be8b455eb9a8758691f6ea90d`.
- Reproduce `python -m tools.probes.cam_native_phase38 --out /tmp/phase38.json`; `python -m tools.probes.cam_phase38_audit --input /tmp/phase38.json --out /tmp/phase38audit.json`.

## Regression gates
- CPU contracts + all CAM tests: **3302 passed**, 8 skipped, 15 subtests passed (326.68 s).
- NightLab/native generation: **1007 passed** (79.72 s).
