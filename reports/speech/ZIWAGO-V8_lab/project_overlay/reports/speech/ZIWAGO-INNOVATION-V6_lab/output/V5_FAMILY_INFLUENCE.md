# V5 family influence sensitivity

**Scope:** historical TRAIN-only, leave-one-family-out fits on three archived supported V5 seeds. This is a sensitivity audit of the aggregate, not a new held-out result or a V6 forward.

All family-level position-0/position-1 hit counts and coverage matched `legacy_cv_failure_analysis_v4.json` exactly. The new pass additionally compares common-fresh paired joint accuracy and mean teacher NLL after dropping one held-out family from the descriptive aggregate.

| Arm | First total / fresh | Action total / fresh | Joint on common-fresh prompts | Mean teacher NLL | Δfirst pp vs native | Δaction pp | Δjoint pp | ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 14/36 (14/34 fresh) | 10/36 (10/36 fresh) | 3/34 | 1.599677 | +0.00 | +0.00 | +0.00 | +0.000000 |
| ridge | 15/36 (15/34 fresh) | 10/36 (10/36 fresh) | 3/34 | 1.570762 | +2.78 | +0.00 | +0.00 | -0.028914 |
| paired | 15/36 (15/34 fresh) | 11/36 (11/36 fresh) | 3/34 | 1.573643 | +2.78 | +2.78 | +0.00 | -0.026034 |
| sham | 11/36 (11/34 fresh) | 7/36 (7/36 fresh) | 2/34 | 1.572778 | -8.33 | -8.33 | -2.94 | -0.026899 |

## Leave-one-family-out aggregate sensitivity

Each row removes the named held-out family from the already OOF-scored pool; no fitting or selection uses that omitted family's labels beyond the original fold scores. First/action cells count every prompt (silent rows are misses); the exact paired transition table uses only rows fresh in both arms.

| Dropped family | Arm | First | Action | Joint | Mean NLL | Δjoint pp vs native | ΔNLL vs native |
|---|---|---:|---:|---:|---:|---:|---:|
| train:0 | native | 9/24 | 6/24 | 2/24 | 1.591463 | +0.00 | +0.000000 |
| train:0 | ridge | 9/24 | 5/24 | 1/24 | 1.572634 | -4.17 | -0.018829 |
| train:0 | paired | 9/24 | 5/24 | 1/24 | 1.573432 | -4.17 | -0.018032 |
| train:0 | sham | 5/24 | 4/24 | 1/24 | 1.567847 | -4.17 | -0.023616 |
| train:1 | native | 8/24 | 7/24 | 1/22 | 1.607599 | +0.00 | +0.000000 |
| train:1 | ridge | 11/24 | 7/24 | 2/22 | 1.576343 | +4.55 | -0.031256 |
| train:1 | paired | 11/24 | 8/24 | 2/22 | 1.580991 | +4.55 | -0.026609 |
| train:1 | sham | 7/24 | 5/24 | 1/22 | 1.584371 | +0.00 | -0.023228 |
| train:2 | native | 11/24 | 7/24 | 3/22 | 1.600143 | +0.00 | +0.000000 |
| train:2 | ridge | 10/24 | 8/24 | 3/22 | 1.563270 | +0.00 | -0.036873 |
| train:2 | paired | 10/24 | 9/24 | 3/22 | 1.566510 | +0.00 | -0.033633 |
| train:2 | sham | 10/24 | 5/24 | 2/22 | 1.566220 | -4.55 | -0.033923 |

## Exact paired changes

Wins/losses compare correctness on identical held-out prompt-position pairs; joint rows require both the first and action positions to be fresh in both arms.

| Comparison | Position | Candidate wins | Candidate losses | Both hit | Both miss | N | Mean ΔNLL candidate−control |
|---|---|---:|---:|---:|---:|---:|---:|
| paired_vs_native | pos0 | 3 | 2 | 12 | 17 | 34 | -0.088221 |
| paired_vs_native | pos1 | 2 | 1 | 9 | 24 | 36 | -0.035734 |
| paired_vs_native | joint_pos0_pos1 | 1 | 1 | 2 | 30 | 34 | — |
| paired_vs_ridge | pos0 | 0 | 0 | 15 | 19 | 34 | +0.004297 |
| paired_vs_ridge | pos1 | 1 | 0 | 10 | 25 | 36 | -0.005464 |
| paired_vs_ridge | joint_pos0_pos1 | 0 | 0 | 3 | 31 | 34 | — |
| sham_vs_native | pos0 | 1 | 4 | 10 | 19 | 34 | -0.081806 |
| sham_vs_native | pos1 | 0 | 3 | 7 | 26 | 36 | -0.030271 |
| sham_vs_native | joint_pos0_pos1 | 0 | 1 | 2 | 31 | 34 | — |
| sham_vs_ridge | pos0 | 0 | 4 | 11 | 19 | 34 | +0.010711 |
| sham_vs_ridge | pos1 | 0 | 3 | 7 | 26 | 36 | -0.000002 |
| sham_vs_ridge | joint_pos0_pos1 | 0 | 1 | 2 | 31 | 34 | — |

## Interpretation

Against `ridge`, the paired arm has the same pooled first-token accuracy (15/36), one action-position win and no losses on common-fresh rows, and unchanged common-fresh joint accuracy (3/34). Its mean all-position teacher NLL is 0.002881 nat worse than ridge. Across held-out-family deletions, joint accuracy never improves over ridge. This is too small and unstable to select H; V6's pre-registered development and confirmation gates remain controlling. The table is a historical readout sensitivity diagnostic, not free generation.

Provenance: script SHA-256 `10cfc636d56f69c0f47e1c3509aba391c82aaeae969b2ffa361735ec1d7a4591`; `paired_fit.py` SHA-256 `7942a6de5deb9adb93a80d5239432fe6a39cfa08249a7662aa8423b44dbdeeb2`; prior failure audit SHA-256 `65bb4ccaa25f85c813f4dc6fc4f41ada3acc342b7b9433fe9e8b3d8841a107c8`. Torch imported: false; model started: false.
