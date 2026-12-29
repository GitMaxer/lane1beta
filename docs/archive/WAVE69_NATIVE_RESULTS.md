# Wave69 — native results (two seeds)

Research branch only. Run [52512077927](https://github.com/GitMaxer/lane1beta/actions/runs/52512077927), commit `d79e6c1c68d558e4b2225606dfa1414279887b75`.
Both jobs passed (72 kernel/regression tests + 1 native organism experiment per seed, 146 test executions total). Primary cortex/SLL seed 19/20, replication 29/30. Physical ticks 3632 per experiment; eval ticks 8714 / 9624. Neither release nor physiological promotion authorized.

## Paired post-replay reversal after autonomous FF aging, passive observer

| Measurement | Primary | Replication |
|---|---:|---:|
| Certified paired contacts | 314 | 292 |
| Matched selected-prefix frames | 132 | 168 |
| Cell observations | 16896 | 21504 |
| Direct AMPA changed | 6246 | 6289 |
| Dendrite v_d changed | 5213 | 7497 |
| Soma v_s changed | 2233 | 2780 |
| Comparator margin changed | 2387 | 2804 |
| Supra-threshold crossings | 0 | 0 |
| Spike differences | 0 | 0 |
| Median changed margin magnitude (mV) | 0.0000076294 | 0.0000076294 |
| Max changed margin magnitude (mV) | 0.0000610352 | 0.0000839233 |
| Max absolute perturbation / absolute starting gap, changed cells | 0.022727 | 0.05 |
| Aged sum-mass interaction L1 | 0.02507504 | 0.02437932 |
| Aged effective-mass interaction L1 | 0.03761245 | 0.03656822 |
| Paired changed logits / matched | 1/30 | 0/33 |
| Paired changed committed selections | 0 | 0 |

Counts represent matched cell observations, not unique neurons. Under stock aging the direct input changed in only 2 / 0 cells, with no downstream changes. Aged intact versus paired reversal at either shared proximal or shared uniform gain showed no changes in emitted spikes or committed decisions. Gain versus each arm's own baseline changed spikes (proximal 18 / 20, uniform 22 / 33); neither improved exact retention. Gains were not dose-matched: proximal whole-execution added direct L1 179.8790 / 180.8251, uniform 603.3589 / 417.0740. Treat these as sensitivity controls, not evidence that replay caused the gain response. Aged specificity arm exact train recall 3/4 / 2/4, protected 0/6 on both. Do not compare primary exact recall to Wave68 as a longitudinal treatment effect: these are separately materialized experiment anchors.

## Artifacts

Primary [artifact 18141451216](https://github.com/GitMaxer/lane1beta/actions/runs/52512077927/artifacts/18141451216), SHA256 of downloaded archive `274538e5429df667f7f37ebe2a28520c02468ad75b74c51f9d1dcb1b4188dce9`.
Replication [artifact 18141586307](https://github.com/GitMaxer/lane1beta/actions/runs/52512077927/artifacts/18141586307), SHA256 `c12132c5a3f49149213480456fac558e33364f4f740fad4d5369ad4925ab13e5`.
Archives verified against provider digests.

## Decision

Aged replay mass physically reached dendrite, soma and exact comparator but remained far below local gap. A whole-input gain altered activity without making replay-pair interventions distinguishable at decisions. Investigate spatial redistribution of authorized *fresh post* mass in Wave70, not greater total replay dose, broader indiscriminate gain, or relaxed release gates.
