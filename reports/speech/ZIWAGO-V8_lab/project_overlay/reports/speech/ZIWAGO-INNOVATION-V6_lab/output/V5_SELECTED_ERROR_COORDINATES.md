# V5 selected error coordinate reconstruction

**Scope:** two archived TRAIN-only, leave-one-family-out probe errors from seed `20264000`. The feature-vector norm is near one. These are readout explanations, not causal neuron attribution or production-W output.

## first token / subject: You → They

Prompt: `You run uphill.`; target-minus-selected-rival logit margin = **-1.749446** (negative means the wrong class wins); `||x||₂=1.000028`.
The top 12 signed coordinate terms sum to **-0.803590**; all other coordinates contribute **-0.945856**. This explicitly preserves cancellation and the residual rather than treating absolute energy as direction.
Absolute margin mass by temporal block: 0.000000, 0.000000, 1.513032, 3.326097, 0.000000, 0.000000, 0.000153, 0.000132; scalar-summary blocks: 0, 0, 0.00015336, 0.000131588.

| Feature coordinate | Block | Signed contribution to target−rival margin | Feature value |
|---:|---|---:|---:|
| 477 | temporal phase 3 | -0.183899 | +0.165223 |
| 425 | temporal phase 3 | -0.154886 | -0.117379 |
| 486 | temporal phase 3 | -0.148655 | -0.120718 |
| 400 | temporal phase 3 | +0.123207 | +0.198370 |
| 505 | temporal phase 3 | -0.121263 | -0.112161 |
| 386 | temporal phase 3 | -0.111063 | -0.101858 |
| 430 | temporal phase 3 | -0.096486 | -0.072338 |
| 272 | temporal phase 2 | -0.088595 | +0.139605 |
| 472 | temporal phase 3 | -0.086128 | +0.137642 |
| 282 | temporal phase 2 | -0.085986 | -0.089585 |
| 480 | temporal phase 3 | +0.076163 | +0.081457 |
| 429 | temporal phase 3 | +0.074000 | +0.103377 |

## action token: walk → run

Prompt: `They walk uphill.`; target-minus-selected-rival logit margin = **-0.778585** (negative means the wrong class wins); `||x||₂=1.000084`.
The top 12 signed coordinate terms sum to **-0.231628**; all other coordinates contribute **-0.546957**. This explicitly preserves cancellation and the residual rather than treating absolute energy as direction.
Absolute margin mass by temporal block: 0.883175, 0.862418, 0.756325, 1.659903, 0.000205, 0.000267, 0.000166, 0.000122; scalar-summary blocks: 0.000205223, 0.00026724, 0.000165985, 0.000122164.

| Feature coordinate | Block | Signed contribution to target−rival margin | Feature value |
|---:|---|---:|---:|
| 510 | temporal phase 3 | -0.121750 | -0.214473 |
| 400 | temporal phase 3 | +0.097893 | +0.174126 |
| 501 | temporal phase 3 | -0.060450 | +0.091504 |
| 416 | temporal phase 3 | -0.056279 | -0.130124 |
| 508 | temporal phase 3 | +0.052975 | -0.164366 |
| 480 | temporal phase 3 | -0.051748 | +0.113915 |
| 388 | temporal phase 3 | -0.047748 | -0.156380 |
| 274 | temporal phase 2 | +0.047599 | -0.050865 |
| 432 | temporal phase 3 | -0.045926 | -0.052475 |
| 418 | temporal phase 3 | -0.045675 | +0.143383 |
| 7 | temporal phase 0 | -0.045387 | +0.072122 |
| 487 | temporal phase 3 | +0.044869 | +0.125219 |

## Interpretation

The first error is a competition between two subject codes (`You` loses to `They`); the action error is `walk` losing to `run` under the teacher-forced `They` prefix. In both, a subset of phase-coded features supplies most of the absolute margin, but positive and negative signed terms coexist. This locates the error in the fitted projection of these saved features; it does not show that an individual neuron encodes a subject or action. V6 M still needs the actual pre-latch input, and V6 H must be judged on its pre-registered data.

Source: `legacy_cv_failure_analysis_v4.json`, SHA-256 `65bb4ccaa25f85c813f4dc6fc4f41ada3acc342b7b9433fe9e8b3d8841a107c8`. Torch imported: false; model started: false.
