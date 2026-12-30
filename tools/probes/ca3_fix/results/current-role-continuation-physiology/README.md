# Stage132 — actual continuation physiology (fixed seed2453)

## Result

Native matched replay of Stage131, on current runtime
`87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`
(checkout `d8bce5d6c5147b59b21cd331584a1efc85435c44`), CPU Torch 2.14.1+cpu,
4×256 neurons, all 50,257 GPT-2 BPE candidates. Same 48 real lessons,
496 train ticks, 94 updates, 40 free observations and 20 genuine teacher STOP
receipts, 664 measured evaluation ticks. Guard exit0 peak798.6 MiB. Source
changes limited to observation hooks in a disposable probe; no weight
changes, no extra physical ticks, no forced output, no heldout fitting.

All 40 free and 20 teacher receipts (actual scores/features, physical tick
provenance and outputs) equal Stage131 after stripping the new observations.
All 3 train wave schedules, ticks, credits, preps, W, bank and clock equal;
whole-owner cross-process digest differs after training (six field-level
comparisons; explicitly recorded), hence no full cross-process owner identity
claim. All per-probe within-process full owner restorations exact.

| Actual decision | Cases with raw PYR spikes | Median total PYR spikes | Eventful | Median best soma minus threshold (mV) |
|---|---:|---:|---:|---:|
| Standalone free first | 4/4 | 32 | 4/4 | +0.1342 |
| Standalone free continuation | 4/4 | 84.5 | 4/4 | +0.8534 |
| Composite free first | 16/16 | 135 | 16/16 | +0.7784 |
| Composite free continuation | 0/16 | 0 | 0/16 | -0.07336 |
| Composite actual teacher first | 16/16 | 154 | 16/16 | +0.7352 |
| Composite actual teacher STOP | 0/16 | 0 | 0/16 | -0.03314 |

**Localization:** all 32 composite continuation observations have zero
PYR spikes, zero raw zonal spikes, zero zonal proposals and zero final
zonal selections across two real four-tick windows. All 32 retain 2048
recurrent selected cells across the 8 ticks, so the mesh is not globally
silent and recurrence is not defeating a nonzero zonal proposal. Loss is
upstream of final mesh arbitration. No observed comparator crossing in
those windows; best margin ranges [-0.08648,-0.07015] mV for free and
[-0.03828,-0.02334] for teacher STOP. Median mean refractory count is zero.
All 32 follow the same actual zone route: first four ticks [0,2], first
continuation window [1,3], next [0,2]. The same second window does **not**
recover a spike. This is a joint route/state signature, not proven causal.

Calcium (pool mean median) 6.0193 on free joint continuation versus 5.8443
on free standalone continuation; actual teacher joint STOP 5.8457 versus
standalone teacher continuation 5.6386. Ado/ATP medians respectively
.18020/.90525 (free joint), .17900/.90591 (free standalone), .17900/.90591
(teacher joint), .17645/.90732 (teacher standalone). These differences
are small and observational; high calcium alone is not a sufficient
explanation, nor does the data establish refractory or metabolic causality.

## Next discriminating test

Same-owner continuation-only intervention, compare limited AHP conductance
relief, Ado relief and matched inactive/temporal controls without changing
route/input/W/bank. Verify actual threshold, native zonal event, real free
EOS and genuine teacher STOP separately. Require no lost original exact
answers and report synchrony/energy. A restored event is not a restored
answer. No policy/default promotion. Separately evaluate new independent
fallback-source request in Ask-to-Test issue #22, not this branch.

## Reproduce

From the exact stock checkout, with `PYTHONPATH=$PWD`, external public GPT-2
assets and a one-thread CPU environment, execute:

```sh
python /path/to/ca3-fix/tools/probes/ca3_fix/results/current-role-continuation-physiology/probe.py --assets /path/to/assets --arm phase > phase-main.jsonl
python /path/to/ca3-fix/tools/probes/ca3_fix/results/current-role-continuation-physiology/audit.py phase-main.jsonl /path/to/ca3-fix/tools/probes/ca3_fix/results/current-role-centered-credit-fresh/results/phase-main.jsonl.gz
```

See summary.json for individual actual measurements and route patterns,
results/ for compressed raw data and guard log, SHA256SUMS for file hashes.
