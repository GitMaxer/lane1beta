# Ziwago SCCO I-24 — State-Invariant Spike Compilation

Research extension of I-23, not a production Mesh replacement. All I-23 files are retained unchanged. New experiments use the actual reduced 3×64 CPU host, and shadow replays have no host writes or independent physiology clock. No claim of biological receptor learning, full language ability, or throughput improvement.

## Mechanism

`ziwago/scco/state_compilation.py`: `select_sources` partitions each zone's **calibration-only** ticks into three equal-count strata ordered by authoritative release. Both comparison policies receive the same per-zone quotas (18,17,17), 52 distinct sources, 52 same-zone unitary edges of weight 3, 64 allocated ports of which 12 are reserved. Variance ranks global Bernoulli variance; stable ranks minimum stratum variance + 0.1 mean stratum variance. Ties use source address. No labels or test statistics enter the plan.

The local reserve transforms release `r` into `max(r,min(1,2.5*r,1.1*threshold/3))`. Threshold, excitation, inhibition and coincidence stay unchanged; the original host snapshot is untouched. The gain cap and margin are engineering choices, not learned or measured biological quantities. It cannot deliver at zero release or guarantee transmission at arbitrary low release, high event rate, or different graph topology. This policy applies to the specific 3-weight same-zone single-edge compiler; it is not a general recurrent-network compensation rule. Output remains determined by the existing LIF compiler and refractory state. The independent single-edge LIF oracle checks every base frame. SEM qualification always receives the original unamplified host release raised to 0.25, as in I-23; only the base compiler gets the reserve. No new clock or hidden decoder.

## Main comparison

Seeds 4903, 5003, 5101; 24 growth + 36 diagnostic fit + 36 test episodes each. IID classes, train gaps 0/24, test gaps 12/36/48, distractors independently sampled. All 288 episodes awake, 12,312 real ticks. Fixed graph and one fit-only diagnostic head per representation per seed; no labels in source/graph selection. All representations use identical held-out episodes. FEC is a group-level pilot: first 24 fit examples train, last 12 validate a whole relation-feature group against RecencyBank alone; admit if mean NLL gain >= .02 and at least three examples improve. Refit selected representation on all 36 fit examples, never held-out examples. This is not a statistical significance test and does not guarantee out-of-sample benefit.

| representation | test correct / 108 | mean NLL | test output events (whole test segment) |
|---|---:|---:|---:|
| all 192 raw zones | 54 | 1.1900 | 14168 |
| 52 variance sources, direct | 55 | 1.1198 | 4254 |
| 52 variance sources, standard BSSC | 40 | 1.2657 | 446 |
| 52 variance sources, reserve BSSC | 55 | 1.1198 | 4254 |
| 52 stable sources, direct | 49 | 1.1266 | 4234 |
| 52 stable sources, standard BSSC | 42 | 1.2510 | 439 |
| 52 stable sources, reserve BSSC | 49 | 1.1266 | 4234 |

All six selected reserve streams equal their respective direct source streams bit for bit over the **entire** new trajectories, not just at test boundaries. No new knowledge from compilation is demonstrated: it effectively relays the selected events under observed conditions. Mean NLL of all main reserve heads remains worse than uniform log(3). Stable selection did not improve prediction under compensation. Four variance-reserve SEM events and three stable-reserve SEM events at final test windows: rare expression, no demonstrated advantage. FEC retains one variance-reserve group and one uncompensated variance group among 12 main groups; total correct counts do not improve. Prior-state variance-reserve control 34/108; training-majority 35/108. Data are small and synthetic; no statistical superiority claim.

Historical confirmation: independent replay of three **existing** I-23 trajectories (not new physical ticks). Same policy, 12,960 recorded ticks; 617/5221 ordinary variance events vs 5221/5221 reserve. All six historical reserve streams also equal their direct source streams bit for bit. Variance-reserve diagnostic score 58/108 vs standard 44/108. Historical and new data not pooled as a single preregistered trial.

Main replay: 221,616 array frames (18 arrays per tick) and all three graph digests identical on second execution. 49,248 base compiler frames checked by independent oracle, plus 51,840 historical frames. No physiological cost of reserve or scan time has been charged to ATP. Calibration is offline and dense; runtime reserve uses the current authoritative actuation only. The raw source control demonstrates the information ceiling of this one-to-one relay, not a full-information bound for other nonlinear representations.

## Sleep and state transfer (separate paired experiment)

Seeds 5209 and 5303. Each organism consumes the same 60-episode growth/fit prefix, then forks via an exact runtime restore: immediate test vs requested natural NREM/REM recovery (calcium policy I-13, no learning or replay), followed by identical 36 held-out cue sequences. Same frozen source plan, relation graph and diagnostic head, including identical feature standardization, used after sleep. Both wake naturally after 3000 model ms, all 144 test episodes awake. 18,336 additional actual ticks counting shared prefixes once; the two branches contain duplicate stored prefixes. All prefix arrays and training features match exactly.

| outcome | immediate | after sleep |
|---|---:|---:|
| boundary mean host release | .367844 | .559134 |
| selected source events (test) | 3669 | 11358 |
| standard compiler events | 487 | 2687 |
| reserve compiler events | 3669 | 9923 |
| raw recency correct / 72 | 32 | 24 |
| standard recency correct / 72 | 28 | 27 |
| reserve recency correct / 72 | 32 | 25 |
| reserve recency NLL | 1.506794 | 1.674794 |
| reserve SEM final-window events | 166 | 307 |

Sleep restored boundary chemistry, but did not restore the tested computational representation: much higher source event counts, changes in dynamics, degraded fixed-head accuracy. Of 1435 missed reserve events after sleep, **all 1435** occurred with eligible ports below threshold, none were caused by refractory state; no extra spikes without a current source. Diagnosed by independent LIF reexecution of all stored base streams. Compensation is not universally invariant even under observed physiological transitions. No duration-matched awake control; sleep effect cannot be isolated from elapsed time, altered routing and other dynamics. No consolidation tested here. Raw direct control also degrades, so perfect base transmission alone would not ensure robust prediction. NLL above log(3) in both branches.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python capture_compilation_24.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analyze_compilation_24.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analyze_compilation_24.py --verify
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analyze_compilation_24.py --historical
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_sleep_compilation_24.py
python diagnose_sleep_24.py
python summarize_24.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

All scripts are research drivers; no checkpoint migration or automatic production activation. See `results/summary_24.json`, `compilation_24.json`, `historical_24.json`, `verify_24.json`, `sleep_compilation_24.json`, and trace NPZ files. Old release files are preserved. Future I-25 should separate identity-preserving relay from actual relation computation: order-sensitive tasks with matched event counts, source-preserving budgeted graph, fixed readout across states, independent FEC validation, and raw-source/recency controls.
