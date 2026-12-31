# P176 — Local margin projection protects old onset, not yet new acquisition
Three complete paired actual native seeds, 9 train arms plus exact old16 replays, 5,817 physical training/evaluation ticks. P176 reproduced a narrow retention mechanism but **failed acquisition gate**. Full-vocabulary 50,257 teacher/free probes and native W credit only; no forced logits/held features.

| Seed | Baseline acquired? | Stock old/held at new6 | Norm-scaled old/held | Margin old/held | New/held (all arms) |
|---|---|---|---|---|---|
|10649 exposed|4/4 + 2/2|0/4 + 0/2|0/4 + 0/2|4/4 + 2/2|0/8 + 0/8|
|10739 exposed|partial 3/4|0/4 + 0/2|0/4 + 0/2|0/4 + 0/2 (3/4 at new3)|0/8 + 0/8|
|10831 fresh|partial 2/4|0/4 + 0/2|0/4 + 0/2|2/4 + 1/2|0/8 + 0/8|

All native correction events feasible; worst actual per-event minimum protected margin change -7.16e-7 FP32 vs stock -0.3293 and norm-scaled -0.3052. The norm-matched control rescales the local original direction by the theoretical projection norm *at each current state*, not a claim that cumulative realized norms are identical after divergent trajectories (see receipt). 2/2 mathematical tests passed. No fresh full qualification, no new knowledge acquisition, no production promotion. Follow-up P193 allows bounded consumption of initial old margin, keeping physical event and vocabulary gates unchanged.
