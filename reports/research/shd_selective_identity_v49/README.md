# V49 — selective native identity risk/coverage with untouched sample panels

02:12–02:15 UTC. [Geifman & El-Yaniv selective classification](https://arxiv.org/abs/1705.08500),
[reject option with conformal prediction](https://proceedings.mlr.press/v230/garcia-galindo24a.html),
[adaptive risk control](https://proceedings.mlr.press/v258/blot25a.html)
motivate explicit rejection; this fixed grid is **not conformal**,
does not claim distribution-free or iid statistical risk guarantees.
Correlated views of one source count as one risk sample.

Fit only V48 (160 stored+40 unstored source samples); 216 predeclared
policies over full-score floor, margin and agreement between full,
native LSH and exact CA3-group ranking. Maximize correct accepted
views with zero wrong-stored or novel accepted source samples
in calibration. Frozen policy file written before acquiring new
test trajectories. Selected native/full agreement, score floor
0.7, margin >=0.2. No live execution permit. Test three fresh
native seed panels, all sample IDs disjoint from prior inventory
and calibration. 240 actual stored DHT episodes,60 never stored,
118,800 actual source local ticks,6,644,898 source event
presentations. Fixed baseline/onset/jitter as V48. No source
duration or informative selection refusals. Native source and
query owners physically executed/restored.

Heldout:
| rule | correct stored views/720 | wrong stored views | novel false views/180 | wrong stored samples/240 | novel false samples/60 |
|---|---:|---:|---:|---:|---:|
|full score unique top only|516|93|68|93|32|
|fixed .025 margin|514|69|57|69|28|
|calibrated selective|481|0|0|0|0|

Selected rule accepts **240/240** exact and240/240 onset-shift
correct, **1/240** jitter correct (239 abstained). Calibration
similarly321/480 correct, zero bad. Thus calibration prevents
observed false recognition in new panels but essentially refuses
under jitter; not solved robust memory. Native contexts and
samples correlated within owners; zero observed errors is not
proof of zero risk. Requalification needed under more novel
sources, native receiver drift, different perturbations. Two
focused tests, sample grouping and shift counterexample.
Next V50 causal per-channel gain normalization (constant gain
and changing gain controls), baseline raw and global gain.
