# Ziwago SCCO I-29 — Functional Recovery Control

Additive research branch over I-28. No production host modules changed. The new policy chooses one of accept, repeat the same sensory prefix, wait 24 model ticks then repeat, or abstain. It never predicts a class, changes the frozen diagnostic decoder or alters the host chemistry directly. This is a reduced CPU 3x64 synthetic order task; it is not language generation or autonomous perception of an arbitrary environment.

## Mechanism

`ziwago/scco/functional_recovery.py`: ridge regression (ridge 8, intercept penalty .1) of completed paired gross utility on the five I-28 pre-outcome features, with standardization floor .02 and clipped standardized features +/-4. Three action scores are clipped to [-error cost, 0] then reduced by the planned extra ticks times the tick cost. Abstain has fixed score. Maximal score wins (deterministic order accept/repeat/wait_repeat/abstain). Non-awake primary windows or actions outside 120 extra ticks are disallowed. If a repeat enters non-awake phase, its output is withheld and extra ticks still charged. No confidence calibration claim; no target argument at choice. Costs set before held analysis: error 1, abstention .35, each extra tick .002 (sensitivity 0/.005, not tuning). Utility is negative cost. Costs are engineering assumptions, not physical ATP; all methods share the cost of the primary presentation, omitted as a constant in paired comparisons.

## Paired physical protocol

New independent seeds 7901/8009 (policy fit) and 8101/8209 (held). All use the I-27 independent order schedule; 32 initial examples for each seed's frozen diagnostic head, 12 anchor repetitions, requested natural sleep, 12 anchor repetitions, 16 new held opportunities per seed (unseen gaps 24/36). The body uses native calcium mode, no weight learning/replay, same route membership. After each primary response snapshot full exported runtime and external RecencyBank, then run four physical alternatives, restoring exactly at each start and after all alternatives. Repeat re-presents the same complete sensory sequence, quiet supplies zeros for equal time; wait_repeat precedes repeat by 24 zero ticks, wait_quiet supplies zeros for the same total duration. The primary trajectory continues without any branch action. Thus held paired choices are counterfactual evaluations, not a continuous policy rollout. Exact endpoint recency checked against independent last-event computation; all physical phase checks from host phase records. The repeated signal is available to the driver, without any true class input; actual target used for evaluation/training only after outcomes.

## Prospective rollout

`run_live_recovery_29.py`: independent seed 8303, common initial prefix, then three arms (accept, learned policy, always repeat). Whole runtime restored only between arms, never between episodes inside an arm. Policy fitted only on the two paired fit seeds. Actual chosen actions execute, affecting subsequent physiology. Same cues and fixed head, different accumulated physical times. This is a single-seed exploratory rollout and cannot establish general superiority.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python capture_recovery_29.py
python analyze_recovery_29.py
python analyze_recovery_29.py --verify
python run_live_recovery_29.py
python -m unittest discover -s tests -v
```

Five new unit tests plus 191 previous tests. Physical acquisition not repeated; analysis re-run exactly. No user corpus is used or redistributed.

## Paired and controlled results

196/196 tests. Controlled designed recovery regimes (120 fit/120 test) give 92/120 correct with the action policy versus 57/120 primary, 28 abstentions, mean cost .11927 vs .525; deliberately synthetic, not physiology.

Four paired seeds: 48,936 executed model ticks, 27,384 retained on primary trajectories and 21,552 diagnostic alternative ticks, 320 exact whole-runtime + bank restores, 544 independently verified endpoint age arrays. All 32 fit and 32 held primary episodes awake; all held alternate actions awake. On the two held seeds primary 22/32, repeat 24/32 (6 repaired, 4 spoiled), wait_repeat 25/32 (7 repaired, 4 spoiled). Equal-time zero inputs give 8/32 and 16/32, respectively. Total extra ticks 2292 and 3060 for always repeat / wait_repeat. Mean end release repeat .22213, wait_repeat .21887, equal-time quiet .22729, wait_quiet .22762; the pause does not demonstrate metabolic recovery. Mean observed zone load repeat .66764, wait_repeat .783995, quiet .19981, wait_quiet .17259, not an ATP energy measurement.

At main cost (.002/tick), mean costs: accept .31250; repeat .39325; wait_repeat .41000; historical confidence gate .2546875 (18 correct/5 errors/9 abstentions); learned policy .3046875 (19 correct/8 errors/5 abstentions, no retries). Historical chemistry threshold accepts all. Training base 29/32 vs held 22/32, training repeats only 27/32 each: learned policy does not generalize a useful recovery strategy at this cost. At zero tick cost (predeclared sensitivity) the model chooses five repeats and four wait_repeats, repairs five errors, 24 correct/3 errors/5 abstentions, 756 actual alternative ticks. It does not show benefit at the main operating point. Hindsight oracle is not deployable: 29 correct and 3 abstentions with 528 ticks. Do not tune the cost using held outcomes.

No intervention directly changes ATP/ADO; equal-time comparisons establish effects of different sensory inputs from the same initial physical state, not the isolated causal role of chemistry. Only 2 fit and 2 held seed trajectories with 16 examples each, diagnostic readout, no native language or SEM integration. No latency or energy savings claimed. The next experiment should test targeted shorter re-presentation and outcome-conditioned gain estimation, with more diverse fit states and a held continuous rollout.

## Continuous prospective results

Seed 8303: prefix 5628 ticks including 3000 requested sleep ticks; natural wake. 9720 total executed ticks, 3 exact restores between arms and 114 independently verified endpoint age arrays. Accept: 14/16 correct, all awake, no extra ticks, mean cost .125. Learned policy: 11/16 correct, 1 error, 4 abstentions, all primary episodes awake, no extra ticks, mean cost .150. Always repeat when primary awake: 7/16 correct, 2 errors, 7 abstentions, 708 extra ticks, mean cost .366625. A repeat at episode 49 enters non-awake phase; all remaining six primary episodes are non-awake. This is a trajectory comparison on one seed, not proof that all retries cause sleep. The primary and learned-policy arms have identical physical trajectories (abstention is output-only); no recovery was chosen by the learned policy. Combined 58,656 executed model ticks, 323 exact restoration checks, 658 verified endpoint age arrays. The additional diagnostic branches and arms are not a single continuous organism lifetime. The key distinction is immediate repair versus long-horizon resource and function preservation.
