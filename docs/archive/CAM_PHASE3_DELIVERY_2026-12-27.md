# CAM Phase III — Native delivery, onset policy and plastic recovery

**Status: synthetic native diagnostics, not G3 acceptance, not a released policy.**

Parent: Phase II (`7cd3e57`). That experiment deliberately called the strict continuous-ALIF, no-recovery generation protocol. It was not the ordinary interactive default: `Flat.pure_neural_generate_response` defaults to releasing fast ALIF adaptation on each external utterance. Do not silently reinterpret the old protocol. Both remain independently available. Phase III changes the diagnostic entry point only, not the organism's default decoder, training, learned weights, release or chemistry.

## Implementation

- `ziwago/evaluation/native_generation_probe.py`: explicit `release_adaptation`, `recovery_windows`, `detailed_delivery` options; default preserves the old raw argmax, one-beam, continuous ALIF/no recovery protocol. Recovery requires detailed mode and complete physical frames. Strict independent observer binds native prefix, exact query bytes, vocabulary, logits digest, clock, output tokens, native EOS and physical source observations. The same full exact runtime is verified before and after each detailed case. All raw logits are detached target-blind outside runtime; public report contains digests and metrics, not the full vector. No reference enters generation, no forced tokens or EOS masks.
- `cam_delivery.py`: physical count ledger per tick (source spikes, raw proposed winners, final fresh winners, recurrent competition and silence); conservation checked, including the actual native `last_spike_nonzero` and counts. Recovery stops at the first observed fresh event, checks all reported windows against chronological frames and reconciles every extra tick. Reset observation verifies actual native fast threshold → slow baseline rebasing, number of changed offsets, preserved slow threshold bytes and exact scope. A forged return or inconsistent source receipt rejects the run. A silent observation is not a valid token distribution or negative label.
- `cam_delivery_frontier.py`: fixed 2 × N onset/dwell policy grid, exact initial runtime+RNG+source for every arm, historical teacher-forced protocol separately observed, family macro onset, paired rescue/loss, raw output, and exact clock cost. Same initial state is not a claim of same pretarget state after differently evolving prefixes. Canonical prefix scores only use the exact matching free prefix; once it diverges or fails to reach a position, the target score is absent. Reference EOS is a separate position; score calculation happens after the native rollout.
- `tools/probes/cam_native_phase3.py`: three tiny native seeds × four disjoint-from-training prompt strings across three declared families × eight independent free arms. Each 2 × 128 tiny Flat trained on the same three synthetic pairs (8 target positions including EOS); arbitrary toy tokenizer/cortex; no evidence of real G3. These are repeated fixtures, not 12 independent semantic families.
- `tools/probes/cam_native_training_dwell.py`: native plastic intervention on the same initial *disposable tiny* before-image and RNG, exact restore before/after each arm, real training and posttraining free evaluation. Separate from the inference policy experiment. Additional physical exposure is a confound; no wall-time or equal-tick learning-efficiency claim.

For one physical frame let (S) be count of source spikes, (P) raw zonal proposals, (F) final fresh destinations, (R) recurrent destinations, (V) recurrent-over-raw vetoes, and (Z) silent destinations. The enforced conservation is (F+R+Z=N), (P=F+V). An eventful window requires \(\sum_t F_t>0\), not simply nonzero (S) or recurrence. With recovery cap (K), observed windows are 1 to (K+1), terminating when fresh evidence appears (or the owner stops for physiological/availability reasons). At a reached exact target prefix the score is \(-\log\mathrm{softmax}(\ell)_y\); otherwise score is **unavailable**, not zero. Both counts and scores retain their own denominators.

## Study A: onset/physical recovery at fixed trained state

Three seeds 17, 31, 53; 12 case-seed exposures per policy, 96 free rollouts, 12 historical teacher traces. Total observed physical ticks (including prefill/teacher): **1122**. All exact runtime, source and RNG restoration checks passed. Source SHA256 `026bb2eee0659301391f85031bfaad5ef0734087eda0bb50417bdfe3f36882ea`.

| Onset / extra dwell cap | Eventful onset | Onset target top1 (all exposures) | Eventful decisions | Full correct + EOS | Physical ticks | Extra ticks |
|---|---:|---:|---:|---:|---:|---:|
| Continuous / 0 (historical diagnostic) | 0/12 | 0/12 | 0/12 | 0/12 | 48 | 0 |
| Continuous / 1 | 12/12 | 6/12 | 48/48 | 0/12 | 174 | 54 |
| Continuous / 2 | 12/12 | 6/12 | 48/48 | 0/12 | 174 | 54 |
| Continuous / 4 | 12/12 | 6/12 | 48/48 | 0/12 | 174 | 54 |
| Release / 0 (ordinary new-utterance default) | 12/12 | 6/12 | 48/48 | 0/12 | 120 | 0 |
| Release / 1, 2, 4 (each) | 12/12 | 6/12 | 48/48 | 0/12 | 120 | 0 |

- All 12 continuous/no-dwell failed at **no cortical spikes**, not at CA3 recall or final competition. The historical teacher forced onset query and raw logits matched continuous/no-dwell free onset **12/12** by exact tensor digests; both had 0/12 eventful first content positions. Teacher nevertheless scored 12/12 EOS positions after feeding its reference prefix through silence, a path free generation could never reach. This is a material evaluation seam, not a production defect inferred from a silent strict metric.
- The default fast-release arm rescued 12/12 onsets and had no silence within the four-position budget. Continuous+one-dwell also rescued 12/12, 45% more measured physical ticks than release (174 vs 120). These are different interventions and trajectories. Additional caps did not buy extra events in this fixture; enabling recovery on top of release used zero extra windows.
- Onset target 1 is correct for basal/apical families across all seeds (6/12); sensory family remains wrong (0/6). At matching canonical EOS prefixes in default arm, six observed EOS ranks were 12, 15, 7, 9, 16, 14; the other six EOS prefix scores unavailable due to divergence. No arm completed even one correct independent short answer; all eventful runs in Study A ended by token budget, not learned EOS. Examples (verbatim native output, default): `dendrites sensory dendrites dendrites`; `predictions dendrites dendrites sensory`; `sensory signals signals dendrites`. No quality or retention improvement asserted.

Raw source of every denominator, frame, query/logit fingerprint and output: [`cam_phase3_delivery_2026-12-27.json`](cam_phase3_delivery_2026-12-27.json), `fixtures[].report.arms.*.rows`, `.summary`, `.legacy_teacher`.

## Study B: plastic dwell training is not a free lunch

Same initial exact tiny owner per seed, same pairs and modules, fresh posttraining ordinary-release free evaluation. Fixed cap 0 vs 1 vs 2; 24 training targets across 3 seeds per arm.

| Training recovery cap | Spiking updates | Eventless targets | Recovered target exposures | Physical train ticks | Posttrain eventful onset | Immediate EOS | Full correct+EOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 12/24 | 12/24 | 0 | 66 | 12/12 | 0/12 | 0/12 |
| 1 | 24/24 | 0/24 | 9 | 84 | 4/12 | 4/12 | 0/12 |
| 2 | 24/24 | 0/24 | 9 | 84 | 4/12 | 4/12 | 0/12 |

9 directly recovered exposures plus 3 changed later exposures; do not identify all 12 improved updates as direct rescues. Extra 18 physical training ticks (+27.3%). After cap 1/2, seeds 17 and 31 produced `""` / `no_mesh_event` on all eight requests; seed 53 emitted immediate learned EOS on all four, also empty text. No correct content. **Reject blanket plastic recovery**, despite doubling native training update coverage. Lack of independent free output is worse than baseline and cannot be explained solely by number of updates. Unequal exposure and changed late physiology/weights remain plausible confounds, not resolved causal attributions. Raw source [`cam_phase3_training_dwell_2026-12-27.json`](cam_phase3_training_dwell_2026-12-27.json), `fixtures[].arms.*.training`, `.independent_free.rows`.

## Next decision

Retain standard release-at-new-stimulus and strict continuous/no-recovery as separate named arms. Do not select deployment caps from these fixtures. Next experiments should pair exposure-matched plastic routes, preserve onset and stop/continue separation, and examine native late-phase adaptation and EOS credit before any improvement is proposed for G3. Actual G3 requires private exact anchor, approved local data and hardware-safe runner; zero G3 checks in this phase. Keep all current default behavior.

## Reproduction

```sh
python -m tools.probes.cam_native_phase3 --seeds 17 31 53 --caps 0 1 2 4 --out phase3.json
python -m tools.probes.cam_native_training_dwell --seeds 17 31 53 --out phase3-train.json
python -m pytest -q tests/test_cam_delivery.py tests/test_nightlab_07_generation_receipts.py tests/test_native_generation_protocol_seam.py
```

Private exact local receiver (do not upload checkpoint/receipt or private case data):

```sh
python -m ziwago.research delivery --factory trusted_local:paused_receiver --anchor private.pt --anchor-receipt private.json --cases independent_cases.json --caps 0 1 2 4 --tokens 16 --physical-ticks 16384 --seconds 300 --disposable --out private_delivery.json
```

Cases: JSON array of `{case_id, family_id, prompt, accepted: [canonical, ...alternatives]}`; canonical must fit the registered token/position budget. Every arm evaluates the same cases without selection; results are research evidence, not release or retention acceptance.

Validation on the cloud CPU: 21 new CAM Phase III tests (173 CAM tests in total); selected CPU contract gate plus all CAM tests **3060 passed, 8 skipped, 15 subtests passed**. Separate Night Lab/native generation seam gate **1007 passed** (may share tests with the selected gate; do not sum as unique tests). Python compilation passed. The GitHub workflow includes both bounded Phase III fixture commands and uploads their reports. No G3 or archived Connectome runs.
