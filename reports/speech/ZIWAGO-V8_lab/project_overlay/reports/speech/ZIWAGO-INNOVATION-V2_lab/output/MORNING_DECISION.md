# ZIWAGO Innovation Night v2.0 — Morning Decision

## Decision

**Runtime physiology/state can causally change the generation trajectory while learned and structural weights, query, preparation, fitted decoder and downstream RNG continuation are held fixed. This did not restore useful speech.** Do not integrate a readiness gate, wait duration, transmitter threshold, early-stop clock, state-consistent projector, or Event Ledger update into production.

The immediate engineering focus should be the *information path from physical events through SLL features into its one decoder*. Continue to capture causal event/readout alignment and named state carriers in a disposable lab, then intervene on one carrier at a time. The present evidence does not justify changing physiology, weights, decoder vocabulary, or production generation.

## Decisive results

| Question | Result | Interpretation |
|---|---|---|
| Does more runtime state improve fixed-W scores? | Four-seed paired teacher-forced state0→4: 6 gains / 5 losses across 59 common fresh positions, mean ΔNLL −0.0134. State0→12: 10 gains / 6 losses, mean ΔNLL +0.0070. Seed directions mixed. | State history can affect readout, but aggregate correctness and NLL do not move consistently together. |
| Does it restore autonomous speech? | New four-seed dose free-run: exact 0/16 for states 0/4/12; first-token correct 1/16, 1/16, 2/16; first fresh event 13/16 at every dose. | More events/history did not produce useful speech or reliable readiness. |
| Is the state effect only a shifted RNG stream? | New paired 0/12 control on two seeds: same W, weights, query/native preparation and aligned RNG fingerprints. Four of eight output strings changed, but both conditions remained exact 0/8, first-correct 2/8, first-fresh 8/8. | Dynamic state changes behavior independently of downstream RNG advancement; no quality gain and no single mediator identified. |
| Is the apparent early-correct/later-wrong prefix a loss of live neural evidence? | No conclusion: the lab raster probe re-bins each prefix with relative boundaries; historical frames move coordinates as dwell grows. Append-stable alternatives failed grouped TRAIN CV. | Treat the earlier prefix result as a diagnostic-encoder artifact, not proof of biological/neural forgetting. |
| Should the diversity clock or memory/learning candidates be promoted? | Clock K=2/D=3 loses held-out quality under same-W comparison. Structured-memory results are mixed/negative. Event Ledger archive gains are small and trade off against retention. | Keep these lab-only; frozen generation is not stable enough to justify adaptation. |

## Controlled state/RNG generation

The paired arm used the same locked train-only raster head per seed and retained all physical state updates. RNG controls were logged for Python, NumPy, Torch CPU, the organism Python RNG and temporal generator. Preparation and RNG fingerprints matched within each pair.

Actual paired outputs include:

- seed 20264014: `". run" → ".."`; `" They." → " They."`
- seed 20264015: `" run walk run" → " They You run."`; `" You You...." → " You walk walk They You run"`; `" run run. You They walk" → " run. run. They run"`

Despite these trajectory changes, neither state condition produced an exact held-out continuation. Empty outputs and punctuation/repetition remain. Fresh-event availability alone is not enough: all eight first positions were fresh, but only two first tokens were correct.

## Temporal feature audit

The offline prefix tool uses four relative bins with boundaries `floor(i*n/4):ceil((i+1)*n/4)`. This changes old event coordinates as n changes. Its “early correct, later wrong” readings are therefore not evidence that the live organism erased a correct representation. Grouped TRAIN CV chose full span over convergence K=2/3/4 (68/143 correct vs 43/143, 56/143 and 59/143). Prefix-mean and fixed-17 absolute encodings also did not beat full span and lacked complete class support in two of four seed folds. Do not adopt a temporal stop rule or either encoding.

## System state and integrity

- Session elapsed 405.3 minutes; about 149.7 minutes remained in the work window at close. The final 24 primary science slots were preserved unused; no job was launched to fill the quota.
- Ledger: 211 primary jobs complete; one primary slot consumed before Torch initialization; one repair slot used for a completed raw generation whose standard rescore dispatch failed. The latter raw trace passed a separate strict one-line-derived rescore but remains `CONSUMED_NO_RETRY` in the canonical ledger. Four older specs remain unused.
- The three latest standard-rescore comparisons (slots 214–216) passed. The first custom attempt (slot 213) failed at `ModuleNotFoundError` before Torch/model initialization. No retry was made.
- No production source, checkpoint, limiter, environment, previous global marker, physiology equation or live learning rule was changed. No `SLL.learn()` or `Mesh.learn()` call was made.
- Final resource reading: 8.65 GB RAM available; calculated process cap 3.46 GB. No active V2 lock. The protected 24-job reserve remains untouched.

## Next actions

1. Keep the proposed carrier snapshot telemetry in `output/IMPLEMENTATION/state_carrier_snapshot.py` as a read-only lab utility.
2. Design a separate approved disposable test that records `u_syn`, `stp_gain`, effective synaptic weights, astrocyte Ca/threshold, dendritic state, membrane/refractory/energy and volume eject before/after each state tick.
3. Use identical prepared snapshots and RNG continuation, changing one named carrier at a time. Do not call correlation a cause.
4. Evaluate both target rank/NLL and actual free generation. Require replicated first-token and full-sequence improvement across at least two fresh seeds before considering a learned readiness mechanism.
5. Keep local plasticity and Event Ledger disabled until frozen generation demonstrates a stable held-out signal and old/reserved retention.

## Evidence and implementation

- Research log: `RESEARCH_LOG.md`
- State causal analysis: `STATE_CAUSALITY.md`
- Candidate code and decisions: `IMPLEMENTATION_CANDIDATES.md`
- Paired state/RNG result: `output/state_rng_control_comparison_vi2.json`
- Slot 241 independent rescore: `output/state_rng_control_rescore_241.json`
- Temporal audits: `output/temporal_readout_vi2_result.json`, `output/raster_rebin_vi2_result.json`, `output/convergence_cv_vi2_result.json`, `output/prefix_integrator_vi2_result.json`
- Lab-only RNG control source/tests: `output/IMPLEMENTATION/state_rng_control_vi2.py`, `output/IMPLEMENTATION/test_state_rng_control_vi2.py`
