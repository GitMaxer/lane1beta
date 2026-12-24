# Ziwago SCCO I-11 — Adaptive Metabolic Cognition

Experimental opt-in conductance regulation in the actual integrated host. I-10 is retained. No change to ATP/ADO equations, load observer, clocks, sleep thresholds, readout, synaptic weights, or SCCO memory algorithm. No automatic application to existing organisms. Three existing host source modules modified, new `ziwago/scco/metabolic.py`.

## Mechanism

Set `core.scco_metabolic_mode = 'both'` (or `'basal'`, `'apical'`, `'off'`, default absent). Set only on an isolated experimental host; the flag is exported in the existing runtime snapshot. At the start of each physical tick the mode is validated before state mutation. After the ordinary chemistry advance, per-zone gains derive from actual local ATP, ADO and previous measured effective load (including calcium). Let `R = ATP/(1+(ADO/.35)**2)`, `L = zone_load + calcium_load_gain*calcium_load_signal`. During NREM **and REM**, `g = max(.08,min(1,.12+.48*R**2,.22/max(.22,L)))`. Awake and explicit host replay ticks use gain 1. Basal mode multiplies AMPA (including basal tree and stochastic background) and local recurrent conductance after normal A1 gating; apical mode multiplies NMDA after SST modulation; both applies both. Existing inhibition, tonic current, OU noise and membrane equations unchanged. No pruning, skipping of physical ticks, or reported-load manipulation. SST activity can still reflect pre-scale apical input. This is a hand-set, instantaneous feedback rule, not learned receptor plasticity or an optimal metabolic controller. The actual host computation still executes, so reductions in model load/spikes are not measurements of CPU or electrical energy savings. Mode can be disabled but prior changed dynamics cannot be undone without a full snapshot.

## Paired actual-host experiment

CPU reduced host 3x64, same 72 BPE windows from I-10, seeds 1559 and 1667, host learning disabled, no tagged replay. 48 training windows (1728 ticks), request NREM, 3000 zero-external-input ticks, then 24 held-out windows (864 ticks) only if naturally awake. Four modes per seed, 39,552 actual ticks overall. Same pre-intervention stream and frozen SEM graph in all variants; off control reproduces I-10. This is a paired diagnosis on previously examined seeds, not independent generalization. Both actual post-wake test windows are fully awake (48 total). No forced wake or chemistry resets. After 3000 ticks, off 0/2 awake, apical 0/2, basal 1/2 (1667), both 1/2 (1559). Both seed1667 finishes REM with ATP .799729, below unmodified .8 threshold; returns to NREM. Basal seed1559 returns to NREM, ATP .761711. No proof that the combined regulator is superior for waking. All comparisons use fixed 3000-tick horizon; no claims about eventual wake.

| Mode | Mean final release | Mean final ATP | Mean final ADO | Mean raw load | Mean effective load | Total cortical spikes | Awake |
|---|---:|---:|---:|---:|---:|---:|---:|
| off | .274146 | .721670 | .451014 | .664695 | .897957 | 34293 | 0/2 |
| basal | .381038 | .783526 | .366398 | .394726 | .617072 | 19257 | 1/2 |
| apical | .262783 | .715307 | .461004 | .676754 | .910255 | 35077 | 0/2 |
| both | .424427 | .803368 | .336866 | .331012 | .552293 | 15538 | 1/2 |

Combined mode reduces mean effective load 38.5% and cortical spikes 54.7% vs off. Mean absolute currents (summed over active columns divided by 3) FF .660->.067, FB .115->.011, inhibition .127->.028. Basal intervention alone helps, apical alone does not on these two seeds; this does not isolate a unique source within the basal tree/recurrence/FF. In particular calcium contributes to effective load and is unchanged in the load model. Per-tick components included in NPZ, with next_raw_load and next_ca referring to post-cortical observation, effective_load to the current chemistry advance (one-tick lag). Mean chemical availability never reaches .65 in NREM (max .610312); recovery still insufficient for default sleep review. The peak and final release are distinct quantities. Both mode mean final release is still below the pre-rest .549805. No live review callback or structural changes from this regulator.

Language: on the two naturally waking variants, 24 held-out six-class next-token windows per run; frozen BSSC52 and SEM readout scores: both/1559 12.5%/12.5%, basal/1667 20.83%/16.67%. Off controls never awake at test boundary; no valid paired post-sleep language superiority claim. No new corpus training, full-vocab language model or old checkpoint required. SEM functional usefulness remains unproven on language. Need independent seeds, longer cycles and active host replay controls before deployment.

## Run

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python run_metabolic_11.py --assets /path/bpe --seeds 1559 1667 --rest-ticks 3000 --workers 4
python analyze_metabolic_11.py
python summarize_11.py
```

BPE assets from user corpus as in I-05, records in results/corpus_10.json. NPZ traces and audit JSON included. Test-only PyArrow fallback inherited. No full-size GPU host, real production checkpoint, or active host replay evaluated. Six new tests, 94 total passed. Next: measure residual load components and explore phase-aware gain regulation with independent seeds, longer horizons, and bounded replay workload. Do not lower wake/availability thresholds simply to force success.
