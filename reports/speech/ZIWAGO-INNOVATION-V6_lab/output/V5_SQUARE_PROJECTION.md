# V5 2×2 square: feature contrast versus OOF readout projection

**Scope:** all saved V5 within-family 2×2 subject×verb squares, evaluated with the ridge probe trained on the other families only. Verb pairs compare the same subject and gold prefix. This is historical teacher-forced data, not V6 acquisition or free generation.

| Contrast | Common-fresh pairs | Nonzero X differences | Positive projected margin changes | Nonpositive | Mean ‖ΔX‖ | Mean Δ target-vs-rival margin |
|---|---:|---:|---:|---:|---:|---:|
| Subject at position 0 | 17/18 | 17/17 | 10/17 | 7 | 0.751583 | +0.070417 |
| Action at position 1, same gold prefix | 18/18 | 18/18 | 9/18 | 9 | 0.628107 | -0.068138 |

## Per seed and family

Each cell reports paired contrasts in the fixed class order from the original analysis. `Δproj` is the difference of the correct-class-vs-rival margins for the two feature vectors; positive means the within-pair distinction aligns with the fitted readout on average for that ordered pair.

| Seed | Held-out family | Subject pairs: ‖ΔX‖ / Δproj | Verb pairs: ‖ΔX‖ / Δproj | Interaction / mean verb-effect norm |
|---:|---|---|---|---:|
| 20264000 | train:0 | 0.579/-0.477; silent | 0.868/+0.817; 0.946/-0.162 | 1.361 |
| 20264000 | train:1 | 0.934/+1.040; 1.228/-2.342 | 0.689/+0.432; 0.693/-0.268 | 2.282 |
| 20264000 | train:2 | 0.896/-1.126; 0.453/-0.667 | 0.585/+0.520; 0.710/+0.462 | 1.801 |
| 20264001 | train:0 | 0.383/-0.133; 0.936/-0.393 | 0.819/-0.026; 0.737/+1.173 | 1.917 |
| 20264001 | train:1 | 0.264/+0.130; 0.289/+0.250 | 0.640/+0.582; 0.525/-0.111 | 1.619 |
| 20264001 | train:2 | 0.862/+0.236; 0.590/-0.075 | 0.551/+0.028; 0.383/+0.025 | 2.052 |
| 20264002 | train:0 | 0.961/+1.387; 0.887/+1.145 | 0.299/-0.010; 0.624/-1.440 | 1.719 |
| 20264002 | train:1 | 1.069/+1.458; 0.807/+0.630 | 0.570/-0.425; 0.819/-2.796 | 2.028 |
| 20264002 | train:2 | 0.879/+0.106; 0.759/+0.027 | 0.291/-0.499; 0.557/+0.470 | 1.564 |

## Decision meaning

The archive supports the distinction between information loss before the projector and loss at the projector: all 18/18 action pairs and 17/17 common-fresh subject pairs have nonzero ΔX, but the held-out readout margin moves in the expected direction for only 9/18 actions and 10/17 subjects. A blank/weak signal in X is therefore not the general explanation for these active teacher-forced pairs; the cross-family projection is the observed failure site in this diagnostic. This does not establish that production W is the cause, because V5's initial trained W is zero in these feature-capture jobs and the projected results use an offline TRAIN-only ridge probe.

Source JSON SHA-256 `8bfd0a3825d7378750f3777c5c5540081d8638796f88f06ec8d90cfa5683637a`. Torch imported: false; model started: false.
