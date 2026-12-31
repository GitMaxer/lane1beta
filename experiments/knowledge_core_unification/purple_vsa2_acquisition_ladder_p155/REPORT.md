# P155 — Native acquisition ladder: undertraining partially resolved, retention NO-GO

Fresh two seeds, four native arms, 16 old waves then 12 new waves, all complete, actual full vocabulary, 5,177 physical ticks. Exact read-only checkpoint restores at seven fixed milestones, no early stopping or inference mutation.

| Seed | Arm | Old2 | Old4 | Old8 | Old16 trained/held | Old after new3 | Old after new6 | Old after new12 | New12 train/held |
|---|---|---:|---:|---:|---|---|---|---|---|
|10649|opposite|0/4|2/4|3/4|3/4, 2/2|0/4, 2/2|0/4, 0/2|3/4, 2/2|0/8, 0/8|
|10649|stock|0/4|2/4|2/4|4/4, 2/2|0/4, 0/2|0/4, 0/2|0/4, 0/2|2/8, 1/8|
|10651|opposite|0/4|2/4|1/4|2/4, 1/2|2/4, 0/2|3/4, 1/2|3/4, 1/2|4/8, 3/8|
|10651|stock|0/4|0/4|0/4|0/4, 0/2|0/4, 0/2|0/4, 0/2|0/4, 0/2|0/8, 0/8|

All strict gates fail. One stock old acquisition qualifies (10649 4/4+2/2 held), then loses ALL old answers immediately after new3 and never recovers; final new 2/8,1/8 held. Opposite phase on same seed qualifies only 3/4 old (not full gate) but restores those final; on 10651 improves final old 3/4 and new4/8+3/8 held compared with stock zero, but old16 was only2/4. Training quantity matters but does not solve stability/acquisition robustly. P165 now compares protected old actual feature subspace from exact exposed checkpoint; P171 localizes raw readout vs feature drift. No default.
