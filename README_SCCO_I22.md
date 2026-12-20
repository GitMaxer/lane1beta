# Ziwago SCCO I-22 — Functional State Retention

Research-only continuation of I-21. No production path, physiology equations, native decoder or previous files modified. Adds a bounded external-clock event-recency representation and delayed prediction experiments on real host event streams.

## Mechanism

`ziwago/scco/state_retention.py`: `RecencyBank(width, bands=(12,36,72), start_tick=...)` retains one int64 last-event timestamp per binary population. At each consecutive external tick it overwrites timestamps for active ports, emits read-only binary membership in disjoint age ranges [0,12), [12,36), [36,72), and expires older entries. No labels, cue boundaries, resets between episodes, internal chemistry or extra clock. Snapshots are copied and validated. This is diagnostic temporal state (TDR), not new learned SEM or a native decoder. Repeated spikes overwrite older events. State payload 8 bytes/port versus 72 bytes/port for a naive uint8 72-frame history, excluding overhead/output; not a measured total memory or throughput advantage over bit-packed or other optimized histories. Age ranges are fixed engineering choices.

## Protocol

Two fresh reduced 3x64 CPU seeds 4409,4513. Uses I-21 `make` (I-06 sensory calibration, fixed route membership [0,1,2], disabled criticality) and I-14 synthetic dataset. For each seed five fresh matched streams: gap 0,24,48 ms blank and 24,48 ms distractor. Each episode first 12 ticks of a noisy class cue, then gap of zeros or an independent random nonnegative normalized 64-vector (same vector repeated through gap), then 12 ticks of common cue C. Target is a fixed permutation of first cue class, never presented to host or shadow. Native learning disabled. 12 growth episodes, 18 distinct diagnostic fit episodes and 18 final test episodes per stream, balanced three classes. Same cues and labels across five conditions for each seed; 36 unique held-out cue instances overall, not 180 independent instances. Continuous within each condition; no episode resets. No sleep requested; zero phase transitions throughout. Blank input does not imply zero cortical activity. First 12 event/chemistry/mesh frames verified identical across matched conditions.

I-21 fixed BSSC and predictive SEM on same actual host frames/chemistry. 52 matched base ports, conductance 3, 8 first-level and 4 second-level reserved ports, receptor power .25. SEM topology frozen before fit. Recency bank applied independently to zone (192 ports), fixed52 and SEM (64). Native Mesh analog output only raw windows. Compare 12 final frames, entire prefix raw frames, 3-band recency at last tick, and same-dimensional exact binary occupancy in each age range (retains overwritten events using raw history). Probe fitting uses train-only normalization, linear classification with bias, 150 steps and L2 .1 as I-20/21; separately fitted per condition/representation. Full-prefix linear probe not an information-theoretic upper bound. Probes not operational language outputs. Independent vectorized last-timestamp oracle checks all bank outputs; repeat analysis verifies every fixed/SEM and recency frame and final graph digest. No labels supplied to graph growth.

Additional exploratory `analyze_transfer_22.py`: fit on 24ms blank fit split; apply identical feature standardization and head to other conditions' held-out cues. Separately fit prior-only heads using recency before current prefix. Reuses main test examples, not independent confirmation. Dataset uses balanced permutations in blocks of three, so neighboring labels are not independent; prior-only may exceed marginal chance. In particular 48ms distractor prior-only zone gets 21/36. Current-cue retention cannot be cleanly isolated from serial correlations with this protocol. A future study should use independent label sampling and independently held-out trajectories.

## Results

25,344 physical ticks, 480 episodes, no phase transitions. 50,688 fixed/SEM frames and 76,032 recency frames independently replayed exactly (and recency matched vectorized oracle). All ten graph digests identical on replay; matched base frames identical. 162 regression tests pass (4 new). PyArrow absence handled by historical test-only import placeholder. Raw data and shadow arrays are saved under results/retention22_*.npz.

Correct out of 36 per condition:

| Gap / input | Zone final12 | Zone full | Zone recency | Zone occupancy | Fixed52 recency | SEM recency |
|---|---:|---:|---:|---:|---:|---:|
| 0 blank | 14 | 23 | 30 | 29 | 26 | 27 |
| 24 blank | 8 | 25 | 32 | 34 | 28 | 27 |
| 24 distractor | 11 | 19 | 28 | 28 | 17 | 16 |
| 48 blank | 15 | 22 | 25 | 26 | 19 | 19 |
| 48 distractor | 11 | 18 | 25 | 25 | 17 | 14 |
| Total | 59 | 107 | 140 | 142 | 107 | 103 |

SEM test events 27,70,26,1,3 respectively; 127 total. Fixed recency improves over final12 (67/180) and full prefix (99/180), but fixed occupancy 117/180. No SEM advantage overall. The compact recency representation aids small-sample probes but not demonstrated autonomous retention or semantic knowledge. For zone recency a head fit only at 24 blank yields 10/36,32/36,28/36,27/36,24/36 across the five conditions; fails at zero gap, transfers to 24 distractor, partially to 48. Prior-only control zone gives 14,15,12,12,21/36 respectively. These data warrant caution, not claims of statistical significance or independent cross-seed generalization.

No sleep retention test, receptor adaptation or live SEM takeover in this release. These remain open. Next step: independently sampled cues, delay-invariant temporal representations (e.g. multiple event ages / age-specific eligibility), compare same fixed readout across unseen delays, preserve source identities in BSSC, and only then compare recovery/sleep retention.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python run_retention_22.py --stage capture --workers 4
python run_retention_22.py --stage analyze --workers 4
python run_retention_22.py --stage verify --workers 4
python analyze_transfer_22.py
python summarize_22.py
```

The archived experiment reports contain per-seed confusion matrices, NLL, exact graph details, phase events and all tested conditions. `summary_22.json` aggregates counts. CPU only; engineering parameters and probe settings not tuned on these held-out conditions. No production feature enabled by default.
