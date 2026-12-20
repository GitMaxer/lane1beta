# Ziwago SCCO I-26 — Functional Representation Alignment

Additive research branch over I-25; no existing host file is changed. All readouts and alignment maps are offline diagnostic instruments, not a second operational decoder. No language training, SEM replacement, or autonomous alignment is claimed.

## Mechanism
`ziwago/scco/representation_alignment.py`: functional source selection ranks each source by the sum of consistent standardized signed class contrasts across three recency bands and two chronological training halves. Equal per-zone quotas (18/17/17 for 52 sources). This supervised training-only ranking is compared against I-24 variance selection; not a causal ranking or proven benefit. `fit_alignment` operates in normalized old-head coordinates, with no labels: mean shift, diagonal mean/scale with scale in [0.5,2], or paired identity-residual ridge. For source anchors X and matching reference anchors Y, center both and solve `D=(Xc Xc.T + 10 I)^(-1)(Yc-Xc)`; map z to `z-mean(X)+mean(Y)+(z-mean(X)) Xc.T D`. This stores two anchor-sized matrices rather than a full feature-by-feature matrix. Reference anchor responses in the immediate branch are counterfactual and not freely available to a live organism. No ATP cost accounting. Prior-moments uses the actual pre-boundary training statistics instead of paired reference anchors. Shuffled-pair control permutes reference rows. Alignment does not modify the old head. Newly fitted diagnostic head receives anchor labels only; fixed equal-count head uses the last matching count of pre-boundary rows. Test labels used only for scoring.

## Experiments
- Positive control, seeds 6301/6407/6503: 40 initial fit, 32 anchors, 40 held-out per seed. Artificial swap of two class-informative coordinates plus offset. Fixed 0/120, paired 117/120, shuffled 42/120, new head 120/120. This is not a physiological model.
- `capture_alignment_26.py`, seeds 6007/6101/6203: reduced 3x64 CPU Ziwago, all three routes locked in `present`, learning and replay disabled, I-13 calcium mode. Independent binary order cues as I-25. 40 pre-boundary examples at gaps 0/12; 32 anchor + 40 held-out at gaps 24/36. Branches share exactly restored prefix runtime and recorded frames. Immediate, requested sleep to first natural wake (3000 ms on all three), unrequested zero-sensory rest of equal duration. Rest calls native `tick` without route lock. Every branch later receives the same cues. RecencyBank continuously tracks 12/36/96 age bands. All 9 branch arrays are validated with independent last-event oracle. Phase audit uses transition records rather than end-of-presentation phase. Continuous long series are confounded by natural sleep: all requested branches reenter NREM during subsequent presentation, quiet rests include one early NREM, and quiet held-out rows are NREM. Two immediate branches also enter sleep. Thus long-series scores are descriptive, not isolated awake retention. `analyze_early_26.py` restricts to first 24 post-boundary examples (12 anchors / 12 held-out), chosen after phase audit before evaluating scores; all are awake on both immediate/requested branches. This post-hoc restriction is not a new experiment.
- `capture_reset_26.py`: two reused seeds (6007/6101), same 40-example prefix then immediate and requested-sleep endpoints. 16 paired anchors, 24 held-out per branch. Restore complete runtime before EACH short trial, verify exact exported state, then present complete A/B/C sequence without internal reset. RecencyBank starts empty per sequence for both initial and independent trials. All episodes awake. 160 exact restored trial starts, 21,276 additional executed host ticks. This is a fixed-point diagnostic, not continuous organism operation; repeated reset also repeats RNG state. No matched-duration awake branch in this short experiment. Same seeds and cues overlap continuous experiment, so these are not independent replications.
- `historical_alignment_26.py`: I-25 archived trajectories (5407/5501/5603) reanalyzed with 12 former test rows as anchors and remaining 12 as held-out. All post-boundary rows awake, reuse is explicit. No new ticks.

## Results
See `results/summary_26.json`, `alignment_26.json`, `early_26.json`, `reset_alignment_26.json`, `historical_26.json`, `controlled_26.json` for counts, NLL, phase exposure, feature error and payload size. In isolated trials all192 fixed 48/48 immediate and 27/48 after sleep, paired 38/48, shuffled 27/48, new head 41/48. Functional52 fixed 27/48, paired 38/48, new head 41/48 after sleep; no claim that selection improves accuracy vs all192. Early continuous all192 fixed 35/36 immediate, 25/36 after sleep, paired 21/36, new head 23/36; functional52 after sleep fixed 24/36, paired 26/36. Historical all192 after sleep fixed 19/36, paired 17/36, new head 17/36. Therefore part of information is recoverable in the fixed-point short-trial condition, but alignment benefit does not generalize to continuous or historical streams. Do not equate state reset with biological recovery, or claim sleep-specific causality absent a pure equal-duration awake control. No speed/energy benefit demonstrated.

## Reproduction
From branch root (same CPU dependencies as I-25):
```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python capture_alignment_26.py
python capture_reset_26.py
python controlled_alignment_26.py
python historical_alignment_26.py
python analyze_alignment_26.py
python analyze_early_26.py
python analyze_reset_26.py
python analyze_alignment_26.py --verify
python analyze_early_26.py --verify
python analyze_reset_26.py --verify
python summarize_26.py
python -m unittest discover -s tests -v
```
Full regression: 182 tests. Verification compares repeat analysis JSON exactly, independently checks recency state against last-event oracle. Physical capture not rerun for verification. No large GPU, trained checkpoint, live linguistic integration, autonomous calibration, or causal proof of the specific physiological driver. Next: context- and phase-conditioned calibration using authentic locally stored paired cues, bounded sparse receptor/feature maps, evaluate short fresh awake windows and continuous operation separately, compare against direct fixed readout and matched-time controls.
