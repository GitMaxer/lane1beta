# HDC76 — state-residual low-bit witness archive, not exact source proof

30 complete actual-source archive comparisons, all raw FP32 native feature receipt SHA verified; only TRAIN means fit once per snapshot, held untouched. Twelve actual vectors per comparison (six each snapshot), 516D FP32 raw24,768B. Per-vector global scale or shared state residual scale + amplitude, exact integer code pack/unpack, no W reconstruct. Median relative L2 over all actual vectors, residual direction cosine, cross-state known observed context classification 60 held comparisons:

| bits | global relative L2 / residual direction / context | state-residual relative L2 / residual direction / context | bytes global / state-residual incl anchors |
|---:|---|---|---:|
|2|.81832 / .09228 / 41/60|.02344 / .70814 / 60/60|1596 / 5772|
|4|.27196 / .14898 / 48/60|.00519 / .98364 / 60/60|3144 / 7320|
|8|.01743 / .87831 / 60/60|.000322 / .99993 / 60/60|6240 / 10416|

Q4 state-residual ~3.38× smaller than original FP32 including two anchors, median ~52× smaller relative error vs global Q4; global Q4 smaller absolute payload but destroys weak source geometry. Q8 residual strongest approximation, ~2.38× smaller. Anchor bytes 4128 per two snapshots, per-row Q4 residual266B (global262B), Q8 residual524B (global520B); relative to raw2064B/row, one shared anchor breaks even after 2 vectors for Q4/Q8, but comparisons neglect version/source metadata. No exact native SHA preservation, no score margin certificate without actual W and no hidden answer. Candidate for approximate replay proposal/diagnostic only with exact source witness fallback; HDC77 investigates truly exact feature archive.
