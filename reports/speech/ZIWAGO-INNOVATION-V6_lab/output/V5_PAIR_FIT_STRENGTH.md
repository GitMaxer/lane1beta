# V5 paired-fit strength audit

**Scope:** offline refits on the same three archived V5 TRAIN captures. This measures how much the auxiliary pair objective moves the ridge weights; it does not measure a forward or prove benefit.

| Objective vs ridge | Median ‖ΔW‖/‖W‖ | Range | Median cosine | Folds with any class Δ norm >10% |
|---|---:|---:|---:|---:|
| paired_vs_ridge | 0.1236 | 0.1037–0.1644 | 0.99292 | 9/9 |
| sham_vs_ridge | 0.3338 | 0.2893–0.3651 | 0.94362 | 9/9 |

## Per-output-class paired weight movement

Relative Frobenius change in each output column, aggregated across the nine seed×held-family fits. Token IDs use the archived six-class GPT-2 BPE vocabulary.

| Token ID | Median ‖ΔW_class‖/‖W_class‖ | Min | Max |
|---:|---:|---:|---:|
| 13 | 0.1151 | 0.0737 | 0.1390 |
| 921 | 0.1501 | 0.1163 | 0.2417 |
| 1057 | 0.0955 | 0.0626 | 0.1348 |
| 1119 | 0.1464 | 0.1086 | 0.2505 |
| 2513 | 0.1044 | 0.0657 | 0.1606 |
| 50256 | 0.1221 | 0.0694 | 0.1375 |

## Fold detail

| Seed | Held-out family | Paired ‖ΔW‖/‖W‖ | Paired cosine | Sham ‖ΔW‖/‖W‖ | Paired cross-family constraints | Sham cross-family constraints |
|---:|---|---:|---:|---:|---:|---:|
| 20264000 | train:0 | 0.1037 | 0.99506 | 0.3544 | 16 | 16 |
| 20264000 | train:1 | 0.1063 | 0.99490 | 0.3505 | 14 | 14 |
| 20264000 | train:2 | 0.1210 | 0.99342 | 0.3651 | 14 | 14 |
| 20264001 | train:0 | 0.1547 | 0.98863 | 0.3040 | 16 | 16 |
| 20264001 | train:1 | 0.1644 | 0.98766 | 0.3024 | 16 | 16 |
| 20264001 | train:2 | 0.1236 | 0.99292 | 0.2893 | 16 | 16 |
| 20264002 | train:0 | 0.1302 | 0.99223 | 0.3174 | 16 | 16 |
| 20264002 | train:1 | 0.1155 | 0.99382 | 0.3338 | 16 | 16 |
| 20264002 | train:2 | 0.1261 | 0.99268 | 0.3441 | 16 | 16 |

## Decision relevance

Paired regularization moves the two subject output columns (IDs 921 and 1119) more than the two verb columns (1057 and 2513): median relative column changes are 15.01% and 14.64% versus 9.55% and 10.44%. That is consistent with a stronger subject-readout effect in this probe, but it does not yield a new joint success; V5 paired has 3/34 joint versus ridge 3/34. The action-only change is one paired win and zero losses, while mean four-position NLL is slightly worse. This is a material weight intervention without demonstrated compositional transfer, not evidence that the SNN features lack information. It cannot substitute for the V6 pre-registered H/DEV/CONFIRM path.

`paired_fit.py` SHA-256 `7942a6de5deb9adb93a80d5239432fe6a39cfa08249a7662aa8423b44dbdeeb2`; script SHA-256 `0c2d4ada45ae0bbfe75dcf9d40e3c63a1caa760dca416ca938ff428f4bcc48e2`. Torch imported: false; model started: false.
