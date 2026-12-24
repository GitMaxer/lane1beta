# Ziwago SCCO I-06 — Sensory-to-Spike Information Preservation

**Experimental opt-in calibration, not a production language switch.** This release starts from I-05, uses the same user-supplied BPE assets (hash-verified) and document-disjoint TinyStories / UD EWT windows. No old trained checkpoint is loaded; all hosts are fresh 3 × 64 CPU organisms. The six target tokens are ` the`, ` of`, ` and`, ` to`, ` in`, ` that`. This is current-token recognition, not next-token prediction, grammar learning or language generation. No VSA-to-decoder bypass is introduced. All readout heads are diagnostic and independent; no output fusion or changes to the production decoder.

## Findings and changes

1. Instrument the actual `ThalamusFO.step`, `CorticalColumn.step`, `DendriticTree.step`, and `USNeuronPool.step` synchronously in a local test context. Copy only diagnostic tensors; restore original methods on exit. The recorder captures FO, effective relay, active-zone mask, tree conductance, AMPA input to the pool (including recurrent contribution), effective FF current, basal and pre-reset somatic voltage, threshold margin, and spikes. Inactive columns are zero-padded in diagnostic features; this is not a physiological zero voltage. A route-only probe controls for routing as a confound. The FO and relay probes reach 100% in matched-state tests, while the original four-tick output spikes are almost indistinguishable. Some loss is due to the conversion from subthreshold states to binary events, not total loss of the upstream signal.
2. `DendriticTree.step` opt-in `center_basal_drive`: subtract `sigmoid(-th/50)*(1+1.5*mg_branch_gate)` from branch response, rectify before multiplying by alpha and applying the existing saturating tree sum. The subtraction is the instantaneous zero-drive term evaluated at current threshold and Mg gate, not a complete physiological counterfactual. Plateau term remains present. This suppresses the nonzero baseline of the nonlinear branch model, not biological tonic activity in general. With default flag absent, unchanged arithmetic. The centered tree is a hypothesis tested in combination with other interventions; its individual superiority is not established.
3. `USNeuronPool.step` opt-in `basal_rise_cap_ms` in [1,20], default 20 (original): `tau_rise=min(cap,tau_d)`. Decay constant unchanged. Preserve existing NMDA, inhibition, metabolism, refractory and adaptive threshold dynamics. `SensoryCalibration` accepts bounded FF gain [1,8] via existing `ff_layer_gain` and applies once on a fresh host only. Selected combination: centering on, rise cap 2 ms, FF gain 4. No changes to the host chemistry equations. Calibration is experimental, not enabled by default, not an acquired synaptic policy.
4. **Full snapshot overlap regression discovered during the pilot.** `Flat.load_runtime_state` passed a pre-existing memo while restoring separate core roots; the overlap preparation in `load_runtime_tree` was skipped. Existing `GWOut.content` views can alias `gw.x`. Restoring a saved view with different contents could overwrite the restored workspace matrix. Prepare overlap-safe sources and target ownership once across the whole core tree before restoring individual roots. A regression test reproduces the defect with preparation disabled and verifies the fix. Pilot failure log preserved. Does not fix arbitrary writes to lightweight shared snapshots, cross-component aliases outside the checked core tree, or guarantee every checkpoint migration.

## Matched-state protocol

Pilot: seed 211, first three distinct contexts per train/test, centering alone and combined variants, 4/12 tick dwell. Initial pilot with some modes stopped on snapshot mismatch; successful follow-up runs recorded. Select combined calibration before main evaluation. Main: seeds 509,607,701; six contexts per train and test excluding first three pilot contexts in each split; all six alternative current tokens from identical preceding two-token state, state restored before each branch, 36 train + 36 test endings per run. Two calibrations (legacy vs combined), two dwell values (4,12), 12 runs. 9,216 physical ticks executed excluding pilot; 864 exact export-state checks prior to alternatives. The main contexts are new relative to this pilot, but are drawn from I-05 data, not a new independent corpus. Alternative endings can be unnatural. Same seed and data schedule used for paired configurations. Actual FO/TRN, dendrites, neuron pools, routing and chemical snapshots. BSSC replay starts from zero and consumes the entire prefix and current token with original host ATP/ADO. Both 1.35 and 3.0 diagnostic wiring use the same three-zone-to-one-port fan-in; no claim of preserving every source identity. Raw flattened heads use train-only standardization; existing temporal features use the original unstandardized fitting protocol in matched tests. Stage diagnostic heads are not production readouts.

| Temporal diagnostic | 4 ticks original | 4 ticks calibrated | 12 ticks original | 12 ticks calibrated |
|---|---:|---:|---:|---:|
| Zone binary spikes | 17.59% | 72.22% | 58.33% | 95.37% |
| Original mesh | 18.52% | 59.26% | 41.67% | 91.67% |
| BSSC 1.35 | 16.67% | 60.19% | 47.22% | 82.41% |

All six zone spike patterns distinct in all 18 main test contexts at both calibrated dwell values (versus average 1.22 and 4.94 in legacy). Exact distinctness does not itself imply generalization. Route-only raw probe near chance. Four-tick comparison controls for dwell; longer dwell alone improves baseline but costs 3× physical ticks per token. No broad computational-speed claim. Full trace NPZ contains prefix and tail spikes, chemistry and ticks for replay. `replay_integration_06.py --mode branch` verifies 13,824 saved BSSC tail frames across two conductance configurations.

## Continuous protocol and diagnostic controls

Fresh hosts, same three seeds, same I-05 48 training + 36 test natural document-disjoint triples; randomized order per split paired by seed, 12 ticks per token. No resets, no host weight learning, no targets sent to host. 3,024 ticks/run, 6 runs = 18,144 physical ticks. Adaptive SEM uses 52 base + 8 level-I + 4 level-II reserved ports; growth only on training prefix, frozen during test. All raw and temporal diagnostic heads in this series standardized with train statistics only. Temporal heads use the existing extractor, not replacement of production decoder. VSA control 100%.

| Temporal diagnostic | Legacy host | Calibrated host |
|---|---:|---:|
| Zone spikes | 21.30% | 80.56% |
| Original mesh | 17.59% | 65.74% |
| Fixed BSSC 1.35 | 16.67% | 26.85% |
| Adaptive 1.35 | 16.67% | 25.93% |

Random level 16.67%. Across three calibrated hosts, 615/1296 test frames have input zone spikes; fixed BSSC 1.35 fires in only 55/1296, adaptive in 53/1296. Mean release declines from .7695 to .4573 (legacy .6100 to .3025). Replaying the same actual chemistry with previously studied bounded conductance 3.0 restores fixed BSSC test accuracy to **78.70%**, 607 active frames. The bounded receptor compensation tested in I-05 and neutral-chemistry control give the same 78.70% on this set, so neither provides additional observed gain; neutral chemistry is a diagnostic only, never production. Selected nonaliasing 64-source graph + buffered release 74.07%; not a parameter-matched universal comparison. Legacy-host gain-3 BSSC only 14.81%, confirming increased conductance alone cannot recover lost upstream information. Conductance variants are offline diagnostic comparisons, not independent generalization evidence. Exact replay of fixed and adaptive frames 36,288/36,288, and six final SEM graphs.

### SEM follow-up on the calibrated continuous traces (post hoc)

Compare 52 identical base ports at gain 3.0, with and without SEM; growth frozen at test. With SEM, its test output events are zero across all three runs. Removing SEM output ports leaves the same base frames exactly. Independent readout fits can still yield different test accuracy because SEM activity during training changes feature statistics and head fitting. No SEM benefit established; the next step is functional temporal association and chemistry calibration at SEM level. See `results/sem_06.json` and `summary_06.json`.

## Run

Python with existing project dependencies, NumPy and PyTorch. From I-06 root, use tokenizer assets extracted from the user-supplied ZIP (not redistributed here). The corpus token-window manifest is already included. Set threads to one for reproducible reduced CPU runs. Examples:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python run_integration_06.py --assets /path/to/assets --seeds 509 607 701 --modes legacy center_fast_gain --dwell 4 12 --contexts 6 --offset 3 --workers 3 --output integration_06.json --full
python run_continuous_06.py --assets /path/to/assets --seeds 509 607 701 --workers 3
python replay_integration_06.py --mode branch
python replay_integration_06.py --mode continuous
python analyze_sem_06.py
python summarize_06.py
```

Opt-in only on a fresh isolated experiment (not a production checkpoint):

```python
from ziwago.scco.sensory_probe import SensoryCalibration
SensoryCalibration(center_basal=True, rise_cap_ms=2, ff_gain=4).apply_fresh(core)
core.life.cfg.ticks_per_token = 12
```

Without this call, default forward equations are unchanged. The full-snapshot overlap fix applies independently of calibration. No automatic migration or adoption of new threshold parameters into an existing trained organism. Patch manifests include before/after hashes; apply to I-05 only, keep a backup. Full package contains traces; small patch excludes large traces. Old checkpoints, full 16×1024, GPU, actual dialog pipeline, long continuous speech, training of a complete language model, SPM/VSG/CRR integration and live language REC are not validated. There are 58 successful integration tests, 137 Python modules compile. No comparison to an optimized large baseline and no proof of general architecture superiority. Next I-07 should use fresh larger document splits and independent seeds; test stable gain and information-preserving SEM with matching 52-port controls, actual next-token prediction before any decoder switchover, and continued fatigue/energy accounting.
