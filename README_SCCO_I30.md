# Ziwago SCCO I-30 — Selective Computational Recovery

Additive research branch over I-29. No production host modules changed. The new action controller chooses accept, repeat the first cue, repeat the second cue, repeat the whole prefix, or abstain. A short repeat takes 12 actual host ticks; the original time ordering is **not** restored by repeating a cue. No new class decoder, no target input to the policy, no physiological overrides. The driver exposes two cue positions from the sensory sequence, not their class identities. This is a reduced CPU 3x64 synthetic order task, not language generation.

## Mechanism and constraints

`ziwago/scco/selective_recovery.py`: ridge regression (ridge 8, intercept penalty .1) predicts gross utility for four actions from the five I-28 telemetry features plus the mean spike density of each original cue's 12-tick window. Standardization floor .02 and clipped standardized features +/-4. Scores clipped to [-error cost, 0], less planned tick cost. Abstain has fixed score. The primary episode must be entirely awake; actions exceeding remaining budget or 120 extra ticks are disallowed. Repeats also require mean release >= .20. This is an engineering gate, not a causal diagnosis. A branch that leaves awake phase cannot answer. Costs kept from I-29 (error 1, abstention .35, extra tick .002; zero cost sensitivity), not ATP measurements. A `RecoveryBudget` caps cumulative recovery at 72 ticks per series for the budgeted policy and matched budgeted first-cue control. No refills, learned long-horizon value function or ATP charging. The unbudgeted full-repeat and fixed actions are separate comparison arms.

## Experimental protocol

`capture_selective_30.py`: two new fit seeds 8401/8501 and two held seeds 8609/8713, 32 initial examples for each seed's frozen diagnostic head, 12 anchor repetitions, requested sleep until natural wake, 12 anchor repetitions, then 12 independently scheduled opportunities per seed with unseen 24/36-tick gaps. Same host/schedule as I-29; no learning/replay in host, calcium mode, route membership fixed. After each primary response snapshot full exported runtime and external RecencyBank. Run first, second, quiet, full branches, restoring exactly at each start and after the last branch. First, second and quiet each cost 12 ticks; full costs the actual prefix duration. Primary trajectory continues without any branch action. No target is used to choose cue positions: index 0 and index 1+gap/12. The correct label is used only for evaluation and completed fit outcomes. Exact endpoint recency checked against independent last-event computation by inherited Trial. Paired choice evaluation is counterfactual, not a continuous policy rollout.

`analyze_selective_30.py`: fit on 24 completed opportunities, held evaluation on 24. Compare fixed first/second, equal-duration quiet, full, fixed random segment, lower-density segment, trained policy, short-only policy, 72-tick budget per held seed, always accept, abstain and hindsight oracle (not deployable). Fit/held seed split and costs specified before capture. Controlled constructed regimes: 120 fit, 120 held; primary always wrong, full always correct, and one short action correct depending on cue density. Model obtains 120/120 with 45 short and 75 full actions, 5940 vs 8640 ticks (31.25% less), not an empirical physiological effect. It does not impose the live session cap in this controlled action-choice illustration.

## Paired results

201 tests passed (5 new). 31,464 executed model ticks, 26,256 retained on primary trajectories, 5,208 alternative ticks. 240 exact whole-runtime + bank restores; 464 independently verified endpoint age arrays. All four seeds woke after 3000 requested sleep ticks, all 48 primary and all 192 alternate windows awake. Fit primary 21/24; held primary 20/24. Held results at .002/tick:

| Method | Correct | Errors | Abstained | Repairs | Spoiled | Extra ticks | Mean cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Accept | 20 | 4 | 0 | 0 | 0 | 0 | .166667 |
| First | 13 | 11 | 0 | 2 | 9 | 288 | .482333 |
| Second | 18 | 6 | 0 | 2 | 4 | 288 | .274000 |
| Quiet | 17 | 7 | 0 | 2 | 5 | 288 | .315667 |
| Full | 20 | 4 | 0 | 4 | 4 | 1716 | .309667 |
| Random segment | 14 | 10 | 0 | 2 | 8 | 288 | .440667 |
| Lower-density segment | 18 | 6 | 0 | 2 | 4 | 288 | .274000 |
| Learned (all/short-only/budgeted) | 20 | 3 | 1 | 0 | 0 | 12 | .140583 |

Learned policy: 22 accepts, one second-cue repeat, one abstention. The repeat retained a previously correct response, not a repair. At zero tick cost, full-enabled policy still 20 correct/3 errors/1 abstention with 144 ticks; short-only 36 ticks and same counts. Oracle (hindsight, no operational access) 24/24 at 192 ticks. The main cost difference is mostly avoidance of one wrong answer, not recovery. Short repeats are 83.22% fewer additional ticks than always full (288 vs 1716) but do not match accuracy. Mean end release first .260270, second .260487, quiet .261379, full .257006. First and second cause higher mean observed load than equal-time quiet (.967964/.901054 vs .527864); no causal ATP measurement. Equal-time second vs quiet: one additional correct, zero lost; first vs quiet: one gained, five lost. No convincing learned selective-repair advantage.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python capture_selective_30.py
python analyze_selective_30.py
python analyze_selective_30.py --verify
python run_live_selective_30.py
python -m unittest discover -s tests -v
```

Physical acquisition is not repeated; analysis re-run exactly. No user corpus is used or redistributed. Diagnostic head remains fixed, not native language generation. Main limitation: re-presenting an old cue creates a new physical event and can overwrite the last-event order. A next experiment should test age-aware, bounded context-preserving retrieval: explicitly store original provenance/time, recover only a virtual representation, never write back a fictitious past spike or change the real clock, and compare with unmodified traces and matched costs. This is not implemented here.

## Continuous prospective experiment

Seed 8803, matched 5580-tick prefix including 3000 sleep ticks, natural wake. Four arms, no within-arm restoration. 9912 executed ticks, four exact between-arm restores, 122 independently verified endpoint age arrays. All 48 primary and final windows awake. Accept 8/12 correct, 4 errors, cost .333333, no extra ticks. Learned budgeted policy 7/12 correct, 3 errors, 2 abstentions, no extra ticks, cost .308333. Budgeted first cue: 8/12, 4 errors, 6 short repeats and 6 accepts, 72 extra ticks, cost .345333. Full repeat: 6/12 correct, 6 errors, 852 extra ticks, cost .642. Final mean release .229771 accept/learned, .223681 budgeted first, .149194 full. This is a trajectory comparison on one seed; no sleep confound during these test windows, but no isolated causal chemistry intervention. Learned policy has identical physical trajectory to accept, since its decisions are accept/abstain only. Total across new physical experiments: 41,376 executed ticks, 244 exact restores, 586 independent endpoint checks. No autonomous selective repair advantage shown.
