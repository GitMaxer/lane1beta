# Ziwago SCCO I-12 — Metabolic Cognitive Scheduling

Opt-in extension of I-11, preserving the original default and existing modes. The new `phase` mode retains the `both` conductance gains, but makes the somatic intrinsic-plasticity target phase-dependent. No changes to physiology equations, wake thresholds, clocks, measured-load observer, SEM, weights or the authoritative language decoder.

## Implementation

`core.scco_metabolic_mode = 'phase'` on an isolated fresh experimental organism. `phase_rate_scale` returns 0.1 in NREM, 0.25 in REM, 1 in wake or an admitted tagged replay tick. `USNeuronPool.step(..., target_rate_scale=...)` uses the scaled target in the rate-error, quantile-based threshold homeostasis and intrinsic gain rule. The original configuration field is unchanged. Intrinsic state itself changes over time (including theta_base, theta and ip_gain); disabling the mode does not restore the old state. Full snapshot rollback is needed. The additional mechanism is not a hard spike cap or sleep-induced skipping of neural computation. All targets are engineering settings, not learned receptors. Legacy mode/awake behavior is preserved; exact awake state comparison excludes only newly introduced mode/context metadata.

In phase mode only, existing NREM tagged replay is admitted when minimum local chemical release >= .65 and maximum previous effective load <= .35, in addition to the existing interval/learning/queue requirements. A blocked item stays queued. An admitted item uses the original gain and rate target for its cortical tick. This is a conservative admission rule, not a hysteretic or predictive scheduler, and does not guarantee a post-replay resource reserve. Actual recorded-credit queue admission/deferral tested using an actual host tick with externally set physiological test conditions. The test verifies consumption and restores normal gain/target for the replay tick; it does not establish memory improvement. Main paired runs have host learning and tagged replay disabled, and the offline SleepReview controller is not attached as a live callback. No synthetic outcomes enter host learning.

## Paired independent initialization experiment

CPU reduced host 3x64, same 72 BPE windows of I-10 (48 training, 24 held-out windows). New host seeds 1801, 1907, not new text documents. Both modes use identical pre-rest history and frozen SEM graph within each seed. 1728 training ticks, request sleep, stop on first natural wake or at 4500 rest ticks, then 864 test ticks only on successful wake. Each of four runs wakes at exactly 3000 rest ticks (the minimum NREM+REM duration). No manual resetting of physiology, forcing wake or lowering criteria. All 96 post-wake windows across four runs fully awake. 22368 host ticks, 22368 exact offline SCCO replay frames, paired input/output prefix and graphs verified. No active host training or tagged replay in main runs; independent tiny sample, same documents as I-10.

| Mode | Wake | ATP at wake | ADO at wake | Release at wake | Mean effective load | Recovery spikes | NREM load | REM load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| both | 2/2 | .821245 | .311846 | .465804 | .472273 | 11448 | .353162 | .709245 |
| phase | 2/2 | .854118 | .257423 | .562677 | .387236 | 6895 | .315447 | .530826 |

Relative reduction effective load 18.01%, spike count 39.77%, final release +20.80%. Not an improvement in wake latency. Mean pre-rest release about .56074; phase restores this mean approximately, not each seed (.5980 vs .5619 and .5273 vs .5596). I-11 both already succeeds on both new seeds. Effective load decomposition with one-tick observation lag: both .197292 spike + .213882 calcium + .061099 other (basal model cost and current terms), phase .119740 + .206520 + .060976. Calcium remains substantial and saturating; reduction primarily from spike component. Actual model load, not CPU energy or biological measurements. No full-size GPU host, long-term behavior or active replay workload tested.

SleepReview offline: default .65 gate never opens, peaks .626083 and .639994 across modes; zero virtual review attempts and 22 deferred slots per mode. Do not lower gate simply to obtain a result. Existing review gate and new tagged-replay admission are distinct; latter uses worst local zone and effective load. No evidence of live structural consolidation.

Language: mean 6-class next-token accuracy both base 18.75%, SEM 14.58%; phase base 22.92%, SEM 25%. 48 held-out predictions per mode, two seeds. Phase SEM differs from phase base by one correct prediction (12 vs 11), with no reliable benefit established. Diagnostic heads fitted on archived awake data; no full-vocabulary generation or production checkpoint tested. Corpus reused rather than claiming new language generalization. Existing corpus archive required separately.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python run_metabolic_12.py --assets /path/bpe --seeds 1801 1907 --rest-ticks 4500 --workers 4
python analyze_metabolic_12.py
```

BPE assets and exact hashes as I-05, rows in results/corpus_10.json. NPZ traces, transition metadata, paired audit, phase and load breakdown included. Test-only PyArrow import placeholder inherited, not for production. 98 tests passed, including 4 new. Next: isolate calcium residual and establish resource-admitted replay under real measured workload, with longer runs/new documents/seeds; preserve fixed wake and review gates and avoid conflating activity with intelligence.
