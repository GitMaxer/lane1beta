# Round 13 — externally conditioned native chemistry response twin

Baseline `24a8da7dc5c1f48e0d96cada9fd6a4a10f3091ee`. **E4/I4/C1/R0 = 15, offline experiment**. No production source, model weights, training policy, real checkpoint, GPU, G3, main or remote modification.

## Evidence and scope

66 actual physical ticks from eleven six-tick tiny native Flat 2×32 episodes (CPU Torch 2.6.0). Five whole training episodes (30 rows, awake and NREM), six held-out episode trajectories (36 rows). Five held-out conditions have novel seeds, stimulus amplitudes/patterns, signed negative reward absent from train, NREM or REM (REM not in train) and a true NREM→REM crossing. The designated interpolation control reuses initial seed127 from training, **but** new cue sequence, amplitude and reward trajectory; it is not evidence of cross-organism transfer. No mixed episode rows in empirical fit; all test rows excluded. Adjacent ticks are correlated, not 66 independent organisms or statistical confidence samples.

Actual owner state is recorded before signed reward, after reward, after the actual physical `OrganismPhysiology.advance` call, and after the full integrated tick including downstream actuators. `last_inputs` supplies measured effective load per zone, Ca, novelty, attention, drive and stress; frame chemical receipt retains effective actuator state separately from raw owner. Observer wraps the native advance call and forwards its original output; it does not change inputs, outputs, physics or training. For three representative episodes (train-awake, held-out negative reward, held-out phase crossing), exact same-owner anchor rollback and 18/18 physical tick output/snapshot digests match observer vs plain native execution. Other episodes have observed digests recorded but were not paired again.

[Raw evidence](round-13-chem-twin-evidence.json), SHA256 `bd0f4e4e85d412e66c92b4913520d80d5725ac1eb8d93d7defcd7db432dbabb9`.

## Independent conditional comparators

- Persistence: carry pre-reward state; stronger reward-only persistence applies the exact known instantaneous signed reward clipping and HT impulse but no physical drift.
- Empirical ridge: train-only standardized features (prior state, measured zonal conditioning and interaction terms, explicit reward and phase), fixed penalty1, no test tuning. Support contract requires known phase and every feature within observed training min/max; a box is a necessary conservative guard, **not** a sufficient statistical guarantee. Unsupported predictions only reported separately as negative diagnostic, never admitted as reliable extrapolation.
- Known-law fixed-phase twin: independent Python/NumPy ATP and ADO semigroup, exact awake pressure convolution/sleep decay, orexin/VLPO midpoint, scalar transmitter relaxations and raw gate calculation using the declared owner coefficients. This independently reproduces known equations; it is **not** a learned novel chemistry law or actual weight trainer.
- One physical model-duration step at a time (1ms). Admit finite bounded native states, declared input domain, known clock and phase. A pre-state-only guard rejects a possible NREM/REM dwell boundary or awake pressure-switch envelope, rather than conditioning on the answer phase. Clock/phase correctness evaluated separately. Actual crossing case begins explicitly near NREM dwell boundary; native transitions at .25ms within tick1. Twin abstains on first row and resumes from a subsequent observed REM anchor. REM physics coefficients are known by design, not learned from REM examples.

A critical restriction: effective load and related drive are actual externally supplied per-tick measurements, **not predictions** of future cortical activity. Windows roll the chemistry state from one initial state using recorded exogenous measured conditions. Thus this is a conditional hardware/physics emulator diagnostic; it establishes neither free-running native dynamics of an unobserved route nor ability to predict language.

## Actual held-out results

35 admitted fixed-phase rows, one correctly abstained observed switch. Zero clock/phase mismatches on admitted rows, raw gate max absolute error 1.11e-16. Error definition: RMSE over all rows and 15 coordinates, each divided by fixed declared model-unit scales (1 for ATP/ADO/pressure/VLPO/OX/NO; 2 for DA/phasic/NE/ACh/HT/cort; 1.2 for eCB). No test-derived normalizer.

| Comparator | Rows | Macro scaled RMSE |
|---|---:|---:|
| One-step persistence | 35 | 0.002689487 |
| One-step reward-aware persistence | 35 | 0.001839610 |
| Known-law one-step raw owner | 35 | 2.78801e-17 |
| Same physics vs full post-tick owner, omitted downstream actuator | 35 | 0.000967150 |
| Physics + observed allostatic-drive source, full post-tick owner | 35 | 2.78801e-17 |
| Open chemistry window, persistence baseline | 35 | 0.006659088 |
| Open chemistry window, explicit reward only | 35 | 0.005641506 |
| Open physics window, omitted downstream actuator | 35 | 0.003100641 |
| Physics window + previously observed allostatic-drive source | 35 | 3.99253e-17 |

Raw one-step maximum absolute coordinate error 1.11e-16. Source-conditioned window max 2.22e-16. These are near floating arithmetic precision comparisons of known equations under observed inputs; no inflated SOTA ratio to machine precision.

Empirical comparison: only **5/35 (14.3%)** held-out fixed-phase rows admitted by the training feature-range guard, all interpolation control. On these same five rows, ridge scaled RMSE6.82116e-5 vs persistence0.001400856 and reward-aware persistence0.001373154 (~20.1× lower than stronger naive baseline, small correlated same-initial-seed sample only). Unrestricted diagnostic on all35 rows ridge0.001692210 vs reward-aware0.001839610; that number mixes unsupported rows and is not a trusted model result. In unseen REM, the unrestricted ridge is *worse* (.003723658 vs .001869457), confirming why phase extrapolation must abstain. No global empirical learner promotion.

## Source-time decomposition is the practical finding

The known raw chemistry flow is already exact under measured input. Missing downstream pressure writer alone contributes full-post pressure RMSE0.003745757; all other single-step coordinate discrepancies remain roundoff. In an open chemistry-only window pressure RMSE rises to .012008724 and ACh/VLPO secondary errors appear. The separate observed interoceptive source is `allostatic_drive` (not post-state target delta). Applying the existing known awake-only threshold/gain/clip to the predicted raw pressure reconstructs full post state; carrying that measured source forward only after its physical tick restores the conditioned window to numerical precision without target-difference injection.

Concrete held-out negative reward case: tick1 RPE=-.5, immediate raw impulse=-.025, after physical decay=-.02475124584; native raw pressure .09342626995, actual allostatic drive .80749617815; existing gain .008 adds .00645996943, observed full post pressure .09988623938. The twin predicts the raw phase and pressure before this later actuator, not a fictional consolidated state. This demonstrates that external surrogate targets must carry source/phase/tick provenance and separate raw owner and later actuation.

Recommended next experiment: keep the exact deterministic chemistry submodel where appropriate; learn expensive unknown cortical-load and interoception-source responses under native matched-state intervention, not re-learn known equations or fit ambiguous post-tick targets. Use actual native traces to compare conditional predictions and uncertainty, matched control support, separate phase-boundary branch and rollback, then test free closed-loop windows without oracle measured loads. Never declare portable slots or useful language based on these 66 reduced native ticks.

## Reproduction

`PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python tools/probes/nightlab_round13_chem_twin.py`

`PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_round13_chem_twin.py` — **6 passed**, including actual same-owner observer parity, signed impulse and exact clocks, actual switch abstention, train-only support, invalid domain abstention and downstream/window source separation.
