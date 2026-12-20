# Независимый пересчёт результатов

Torch-free пересчёт из raw cases.jsonl. Все восемь model jobs должны быть PASS, без checkpoint и target leakage.

## Capacity: все 4 кадра против последнего, held-out / reserved

### capacity_a
- last: held-out 29/64, NLL 1.3675; reserved 29/64, NLL 1.3690.
- window: held-out 50/64, NLL 1.1118; reserved 47/64, NLL 1.1163.

### capacity_b
- last: held-out 17/64, NLL 1.3751; reserved 18/64, NLL 1.3666.
- window: held-out 58/64, NLL 1.0763; reserved 57/64, NLL 1.0740.

## Warm readout + local learning

### language_a
- center_W — epoch 0: test 12/18, NLL 2.0909, free exact 2/6; epoch 4: test 11/18, NLL 2.0688, free exact 1/6.
- center_WZ — epoch 0: test 12/18, NLL 2.0909, free exact 2/6; epoch 4: test 12/18, NLL 2.0595, free exact 2/6.
- window_W — epoch 0: test 11/18, NLL 2.0289, free exact 1/6; epoch 4: test 6/18, NLL 1.8439, free exact 0/6.

### language_b
- center_W — epoch 0: test 9/18, NLL 2.1490, free exact 1/6; epoch 4: test 8/18, NLL 2.1262, free exact 1/6.
- center_WZ — epoch 0: test 9/18, NLL 2.1490, free exact 1/6; epoch 4: test 8/18, NLL 2.1153, free exact 1/6.
- window_W — epoch 0: test 10/18, NLL 2.0885, free exact 1/6; epoch 4: test 6/18, NLL 1.9062, free exact 0/6.

## Cold start

### cold_a
- cold_center — epoch 0: test 1/18, NLL 2.3026, free exact 0/6; epoch 4: test 7/18, NLL 2.2762, free exact 1/6.
- cold_window — epoch 0: test 1/18, NLL 2.3026, free exact 0/6; epoch 4: test 6/18, NLL 2.0501, free exact 0/6.
- cold_window_balanced — epoch 0: test 1/18, NLL 2.3026, free exact 0/6; epoch 4: test 3/18, NLL 2.2761, free exact 0/6.

### cold_b
- cold_center — epoch 0: test 1/18, NLL 2.3026, free exact 0/6; epoch 4: test 2/18, NLL 2.2752, free exact 0/6.
- cold_window — epoch 0: test 1/18, NLL 2.3026, free exact 0/6; epoch 4: test 6/18, NLL 2.0496, free exact 0/6.
- cold_window_balanced — epoch 0: test 1/18, NLL 2.3026, free exact 0/6; epoch 4: test 0/18, NLL 2.2663, free exact 0/6.

## Retention

### retention_a
- new_only — epoch 0: test 11/18, NLL 2.0688, free exact 1/6; epoch 2: test 12/18, NLL 2.0637, free exact 2/6.
- new_plus_replay — epoch 0: test 11/18, NLL 2.0688, free exact 1/6; epoch 2: test 11/18, NLL 2.0572, free exact 1/6.

### retention_b
- new_only — epoch 0: test 8/18, NLL 2.1262, free exact 1/6; epoch 2: test 7/18, NLL 2.1211, free exact 0/6.
- new_plus_replay — epoch 0: test 8/18, NLL 2.1262, free exact 1/6; epoch 2: test 7/18, NLL 2.1150, free exact 0/6.

## Fresh-event gate

Для каждой job указаны число предсказаний и число emission при отсутствии свежего event в текущем физическом шаге.

- capacity_a: 0 predictions; stale-only emissions 0.
- capacity_b: 0 predictions; stale-only emissions 0.
- cold_a: 485 predictions; stale-only emissions 0.
- cold_b: 503 predictions; stale-only emissions 0.
- language_a: 374 predictions; stale-only emissions 0.
- language_b: 369 predictions; stale-only emissions 0.
- retention_a: 295 predictions; stale-only emissions 0.
- retention_b: 293 predictions; stale-only emissions 0.
