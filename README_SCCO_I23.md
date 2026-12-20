# Ziwago SCCO I-23 — Temporal Invariant Engrams

Research-only continuation of I-22. No production module or previous release file modified. Adds an independent external-clock ordered-event relation bank, IID-label delayed prediction experiments on real host streams, a source-identity comparison, and idealized controls. The new relation bank is a diagnostic structural-event mechanism, not the native decoder or a LIF replacement for BSSC/SEM.

## Mechanism

`ziwago/scco/temporal_invariant.py`: `TemporalRelations` retains the last event tick and release at that event per input port. At calibration, count actual target events conditional on prior source in four age intervals (0,5], (5,12], (12,36], (36,72] ticks. Same-tick and self pairs excluded. Require earlier and current release product >= .18; the input release used in real experiments is host release raised to power .25 as in previous SEM work. Background is unconditional target frequency, not conditioned on phase or chemistry. Smoothed lift is H/(N+4) - B/(T+4), where H is qualified hits, N source-band exposure ticks, B target events, T calibration ticks. Minimum 12 exposures, four hits, lift .04. `short` ranks only first band; `wide` pools all four bands; `multi` requires support in at least two bands and ranks by the second-largest positive band lift times sqrt(hits). All permit at most 12 relations (not necessarily equal numbers). In multi, accepted relations generalize across the declared 1–72 tick horizon, including bands without training evidence; this is an engineering hypothesis, not proof of invariance. The selected graph is frozen before diagnostic head fit. Binary relation outputs occur at current target event if the prior source is within the accepted interval and the stored/current releases qualify. No label, episode boundary, internal timer, native output selection or host write. Repeated spikes overwrite earlier source age; no persistent reactivation, LIF, learned receptor, online graph eviction or checkpoint support for this independent bank. Calibration uses bounded but dense int64 counters (4 x width x width, plus source trials and background), width <=256 and at most eight bands. Released at freeze. Frozen state last tick and release payload 16 bytes/input, excluding overhead/graph. Not a performance or memory-saving claim.

## Protocol

Three new CPU seeds 4603, 4703, 4801, reduced 3x64 host, I-21 sensory calibration, fixed route membership [0,1,2], native learning off. Per seed 24 unlabeled growth episodes, 36 disjoint fit episodes and 36 test episodes. Every first cue class independently sampled uniformly with replacement, unlike I-22's grouped class permutations. Independent gap and distractor draws. One 12-tick noisy class cue, gap with zero input or independent normalized random vector, 12-tick identical common cue. Training gaps 0 or 24, held-out gaps 12, 36, 48; no test label or future cue reaches host or graph. All episodes continuous without resets; no phase transitions. Unequal sampled class counts are expected; report balanced accuracy as well as raw accuracy. Targets are a fixed permutation of first cue class, not natural language or autonomous actions. Fixed fit-only linear head (train-only normalization, bias, L2 .1, 150 steps) per seed and representation applied unchanged to all held-out delays and noise conditions. Prior-only uses state immediately before episode, to check serial effects. No cross-seed head generalization claim.

Three input representations: all 192 raw zone ports; alias52 BSSC (same historical I-22 conductance 3 and shared target port for equal column indices); unique52 BSSC (52 distinct source indices selected by Bernoulli variance in growth prefix only, conductance 3, physical source-zone identity retained in threshold assignment). Selection is fitted retrospectively to growth prefix; no test access. This comparison changes fan-in and coverage as well as identity; not an isolated identity intervention. Both BSSC graphs have 52 active base ports, not matched number of connections or activity. New banks use same 12-slot ceiling per representation. Compare final 12 raw frames, 3-band recency at boundary, prior-only recency, final12 occupancy of new relations, and concatenation with base recency. Historical AdaptiveMesh uses I-22 configuration (8+4 SEM ports, predictive, power .25); its base frames match alias52 exactly and graph freezes after growth. All experimental readouts are diagnostic heads, not operational language outputs.

Independent idealized controlled task, three fresh RNG seeds 5011,5101,5209. 120-tick blocks, 3 cue source ports, identical 8-tick target burst on fourth port, independent one-event distractor on one of four other ports with probability .5. Cue labels IID; train gaps 1/20, test 10/40/60, neutral release 1, same default qualification and budget as physical runs. 24/36/36 growth/fit/test per seed, fixed head across unseen gaps. This is intentionally easier and not Ziwago physiology. Six unit checks include isolated single-spike motifs using lower .005 lift fixture (necessary for sparse broad band); main controlled and real default .04 unchanged. Initial single-spike fixture at .02 failed because rate lift was diluted by wide-band exposure; fixture corrected, not a result of tuning real test thresholds.

## Results

12,960 physical ticks, 288 episodes, all awake. 108 independent held-out cue instances; test class counts 33/41/34 and gaps 36/28/44 at 12/36/48. 194,400 array frames replayed exactly (15 arrays per physical tick; includes raw zone base, BSSC bases, recency and relation outputs), three graph sets identical; independent vectorized prior-event oracle agrees on 116,640 relation frames (9 streams per tick). Legacy SEM base exactly matches alias52; legacy graph frozen, not claimed independently replayed. 168 regression tests pass (6 new). Historical PyArrow test-only import placeholder retained.

Correct out of 108, one fit-only head per seed/representation across all test conditions:

| Representation | Final12 | Recency | Prior-only | Multi only | Recency + multi |
|---|---:|---:|---:|---:|---:|
| Zone192 | 43 | 48 | 39 | 37 | 47 |
| Alias52 | 36 | 40 | 43 | 39 | 39 |
| Unique52 | 33 | 47 | 30 | 36 | 47 |

Train-majority control 36/108; mean per-seed balanced accuracy of zone/alias/unique recency 45.10/35.79/40.06%. Mean NLL 1.5205/1.6080/1.6531, worse than uniform NLL log(3)=1.0986: accuracy improvement does not imply good probability calibration. Historical SEM recency 40/108, matched base+final12 SEM 39/108, zero SEM events in final test windows. No reliable advantage for new structures. IID scheduling removes designed serial label dependence, but prior-only scores can still fluctuate; no significance claim. I-22 separately fitted per condition and reused cues across conditions; not directly comparable.

Multi graph counts zone/alias/unique 36/14/29 (36 maximum each across seeds); short 36 each; pooled wide zero all (insufficient lift after pooling). These are equal ceilings not matched actual graph sizes. Final12 multi output counts 35/21/0. For the selected relations there were 70/27/0 target event visits and 35/21/0 raw temporal opportunities, all qualified: SEM chemistry gate did not discard available opportunities at this boundary. Unique52 acquired structures had no target visits in final test windows, despite 29 acquired relations. Mean original host release dropped .79276 -> .45515 -> .27062 (growth/fit/test). BSSC sparsification/source selection may contribute to reduced target expression; this diagnostic does not establish a causal physiological mechanism. Source identity preservation yielded 7 more correct answers than alias52 recency, but lower activity, no multi expression and worse NLL; not proof of superiority.

Idealized task: final8 38/108, recency 51/108, short 33/108, wide 108/108, multi 108/108. Wide found all three desired directed source->common relations and no distractor relations in each seed. Multi found all three plus 3 total distractor relations across seeds. Thus wide and multi both demonstrate delay generalization in controlled domain; multi not superior and can admit nuisance pairs. No physiological or language conclusion from this result.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python run_invariant_23.py
python analyze_invariant_23.py
python analyze_invariant_23.py --verify
python run_controlled_23.py
python compare_sem_23.py
python diagnose_23.py
python summarize_23.py
```

Raw host frames and saved shadow arrays under `results/invariant23_*.npz`, detailed results `invariant_23.json`, `verify_23.json`, `controlled_23.json`, `legacy_23.json`, `diagnostic_23.json`, `summary_23.json`. No production path changed. Next: isolate loss of expression by training-time vs later chemistry and source persistence, use matched fan-in/port budgets, train-only stability-aware source selection and functional qualification with an independent validation split. Do not weaken SEM gating blindly. Test matched recovery/sleep only after reliable baseline predictive representation, then return to real-language holdouts.
