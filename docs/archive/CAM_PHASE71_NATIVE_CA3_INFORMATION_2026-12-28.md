# CAM LXXI: bounded local soft-information CA3 writer

**Experimental negative/mixed result, default off.** A distinct per-neuron soft mutual-information surrogate, not a reproduction of partial information decomposition or the external Infomorphic training algorithm.

## Mechanism

For each actual native bipolar CA3 source bit xi∈{−1,+1}, recurrent field f=W xi and local soft firing probability p=sigmoid(2 f), keep discounted binary-class counts C_y and positive soft mass S_y for that neuron (decay 0.95, strictly interior prior). After the observed write's source event, estimate q=(S0+S1)/(C0+C1) and q_y=S_y/C_y. Mutual information I=H(q)−Σ_y(C_y/C)H(q_y), with binary entropy H. Per-observation derivative times effective count C, propagated through the local sigmoid, gives g_info=2p(1−p)[H'(q)−H'(q_y)]. Add a bounded term clip(0.5 g_info,±0.25|g_CE|) to the ordinary polarity-preserving local logistic gradient g_CE=2(y−p). Form symmetric rank-one local update (g xiᵀ+xi gᵀ)/(2N), exact zero diagonal. Preserve actual native CA3 capacity decay and all other native matrices. Zero-strength instrumentation uses exactly the prior native local logistic update (not a mathematically equivalent but rounded rewrite).

O(N) auxiliary statistics 4,096 bytes at actual 128-neuron CA3 fixture, independent of history length. Existing native recurrent auto matrix remains; no overall quadratic-to-linear memory claim. Independently reconstructed actual native source code, decayed W, field and soft statistic hashes, MI derivative, effective update and resulting W per actual store; exact zero-strength logistic control W/direct/live parity. Mean observed soft MI 0.001556 nat (max 0.003221) across 624 actual information-arm stores.

## Fresh 557/563/569 × loads16/32/64/96

Actual 3,120 native learning ticks, 10,800 actual read-only native CA3 step ticks including unknown controls, and 9,360 separate direct completion calls (no physical ticks). The same actual source codes and unrelated sequence/association matrices match across all five arms. Each model evaluated 1,872 known direct cues and 1,872 known live physical cues, plus unknown live controls.

| Known top-1 at load | Native Hebb (direct/live) | Storkey | Logistic | Information surrogate | **Raw live projection** |
|---|---:|---:|---:|---:|---:|
|16|14 / 9|140 / 52|129 / 14|127 / 14|54|
|32|12 / 9|71 / 29|55 / 18|55 / 18|111|
|64|17 / 10|101 / 23|70 / 17|71 / 19|197|
|96|16 / 11|82 / 24|58 / 13|59 / 15|292|
|Total /1,872|59 / 39|394 / 128|312 / 62|312 / 66|654|

Zero-strength logistic control exactly equals otherwise identical ordinary logistic arm. **Raw actual direct corrupted cues achieve 1,849/1,872 top-1**, far above any completed arm. The information arm changes 1,805/1,872 direct cues but corrects zero previously wrong raw direct top-1 and degrades 1,537 formerly correct ones. Live completion changes 1,868/1,872, corrects 20 and degrades 608 raw top-1. Thus small incremental effect over logistic (+4 live, same aggregate direct top-1) is not evidence of practical improvement; ordinary Storkey performs better than information on both completion measures yet also degrades compared with the raw controls. Keep the surrogate off; investigate conditional recurrence admission and raw-cue preservation instead of increasing information strength. No claim of storage capacity, generalization, speech, or GPU benefit.

Source SHA 20d8bb67127e1671c8b0689cc0d691e394db63fa732f655c0b3cdca42f24f76f; [raw gzip JSON](cam_phase71_native_ca3_information_2026-12-28.json.gz) SHA 308e62c88a174d26e8f846697d56cf6f3464d91d4e7e43a04ca25f321fe07927; [independent audit](cam_phase71_native_ca3_information_audit_2026-12-28.json) SHA 9cbf74cac84f7c132599baab84d3d7e226853eeda400da048e952fbcea35a865.

## Research context

[Redundancy maximization as a neural learning principle](https://www.nature.com/articles/s41467-026-78777-2) and the [authors' Infomorphic Networks repository](https://github.com/Priesemann-Group/Infomorphic_Networks) study information decomposition/local learning. Our one-event binary soft MI surrogate and actual native CA3 update geometry differ; no reproduction or equivalence claim. The actual raw control illustrates why improving a surrogate or local writer is insufficient evidence of downstream useful recall.

## Regression gates

Focused 2 passed. CPU contract + CAM: 3,405 passed, 8 skipped, 15 subtests passed (385.17 seconds); NightLab/native generation: 1,007 passed (80.93 seconds). Separate selections, not additive.

G3_tested=false; release_permitted=false.
