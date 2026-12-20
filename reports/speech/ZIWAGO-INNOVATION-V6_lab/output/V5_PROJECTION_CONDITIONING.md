# V5 TRAIN projection conditioning

Historical analysis only. Each fold fits on two of three V5 TRAIN families; no held-out labels enter the conditioning calculation. X contains only fresh rows. The paired arm appends exactly the cross-family difference rows used by `paired_fit.fit`.

| Fit design | Median numerical rank / 516 | Rank range | Median nonzero-spectrum condition | Median ridge-Gram condition | Median paired penalty rows |
|---|---:|---|---:|---:|---:|
| Ridge X | 32.0 | 30–32 | 29.23 | 159.1 | 0.0 |
| Paired augmented X | 32.0 | 30–32 | 26.55 | 163.8 | 16.0 |

The effective design rank is bounded by the number of training rows, far below the 516 output dimensions. Pair penalties append additional observed feature-difference rows; they may improve conditioning in directions represented by those differences, but they cannot create directions absent from X. This is a geometric property of the archived V5 folds, not evidence that V6 H will or will not work.

JSON: `v5_projection_conditioning.json`; source SHA-256 `d38632321ee940e1213578217a160e3b23fb98df9e02ec8b2feb413d50f8ef50`; Torch imported: false; model started: false.
