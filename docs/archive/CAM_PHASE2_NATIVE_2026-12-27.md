# CAM Phase II — measured native mechanisms and honest abstention

Research branch, previous commit `9323773d77862bb593efe1c83072bcf171024eb6`. That commit's GitHub Tests and Python syntax workflows both independently passed. Main and the original G3 checkpoint remain untouched. This wave expands executable experiments and source-reliability integration, rather than authorizing new physiology or live weights.

## 1. Native CA3 capacity frontier (isolated Hippocampus)

`python -m tools.probes.cam_native_ca3_frontier --width 64 --loads 8 16 32 --noises .1 .2 --overlaps 0 .3 --out /private/new-ca3.json`

[Full receipt](cam_phase2_ca3_frontier_cpu.json), 12 cells, 3 independent development and 3 independent test seeds. Actual native `ca3_store` and `ca3_retrieve` on small CPU Hippocampus owners, independently verified exact terminal parity with the read-only trajectory. No physical ticks; explicit assigned cognitive fixture clock. Sequence is reset between independent pattern writes to avoid artificial training adjacency. Read index is selected on dev before test, target-free at use. The comparator unknown-admission threshold is a fixed diagnostic nearest-bank bit threshold .95, **not an active native rejection policy**. Cells share banks/cue noise by seed; do not aggregate cells/individual bits as independent measurements.

Independent random patterns, 20% corruption:

| Load | Cue bits | Dev-selected early bits | Native final bits | Exact early / final | Unknown false admit early / final |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8/64 | 79.69% | 96.35% | 91.08% | 37.50% / 33.33% | 0% / 8.33% |
| 16/64 | 79.69% | 86.85% | 67.81% | 6.25% / 6.25% | 0% / 25.00% |
| 32/64 | 79.69% | 72.59% | 61.72% | 2.08% / 6.25% | 1.04% / 31.25% |

**Negative outcome:** at 32/64 the early read has lower bit accuracy than the original cue and worse exact recall than terminal. With overlap .3, load 16, 10% noise, early 80.31% bits vs cue 90.62%, zero exact recall. No unconditional early activation. The native final trajectory can be harming already correct bits, but that does not make early reading a solution.

A [second matched chemistry fixture](cam_phase2_ca3_chemistry_cpu.json) uses `--loads 16 32 --noises .2 --overlaps 0 .3 --ach .2 --ado .6 --tick 13`: the native read window grows 7→10 iterations; dev-selected early output unchanged. In the independent 16/64 bank terminal accuracy 64.19%, false admit 45.83%; at 32/64 terminal bits 60.43%, false admit 37.50%. Mechanism probes only; not a new endogenous or biological chemistry rule.

## 2. Native STP hidden-state causal sensitivity

`python -m tools.probes.cam_native_stp_chain --seeds 17 29 53 --delays 1 8 32 128 --output /private/new-stp.json`

[Native fixture receipt](cam_phase2_stp_chain_cpu.json) describes actual 5×3 `GenesisSynapse` read/advance operations on disposable same-state owners. Early perturbations are legitimate exogenous fractions; held-read input is identical. Two independent distributed directions plus disconnected input, paired plus/minus at two radii, resource-only block and transplant controls, unchanged weight/nonresource/RNG receipts. No new learning rule or real Flat update. 12 cases (three seeds, delays 1/8/32/128), 36 directions, 72 paired radii / 144 signed rollouts. Disconnected direction exactly zero; direct held-read derivative exactly zero. Nonzero hidden resource path remains at 128 silent ticks. Mean active-direction response magnitude falls .0190618→.0148356 (delay 1→128). Max native vs analytic held-read secant discrepancy 8.315e-6; resource derivative 2.924e-5; loss derivative 2.297e-6. All specified native swap/block/restoration constraints pass.

This confirms the *causal physical resource-mediated sensitivity* in the controlled owner. It does not show that the native learner can assign useful credit across that path, or that G3 language improves. Next experiment: finite-difference reference versus actual local eligibility rule on an independently observed delayed task, with comparable old/new behavior. Do not mix this proposal with unconditional CA3 change.

## 3. Exact target-state source calibration

`ziwago.research.cam_stepwise.capture_cam_source_pairs` measures the genuine gold-prefix path with the existing `_language_token_distribution`. All-on and four one-source-gain-zero controls start from identical full pretarget runtime-state SHA (including RNG); each nested strict evaluation restores exact bytes, all arms share the physical clock boundary. Each scored target is attached *after* the causal forward call. The unmodified prefix path advances once and its repeated baseline output is checked. Full registered vocabulary and contiguous native frames required. Nonfinite/missing/eventless comparisons do not receive NLL labels; all attempts remain in the denominator. This is a fixed source-gain intervention, not an ablation of all functions of a source, and not a production free trajectory.

`cam_calibration.fit_source_reliability` fits family-balanced train-only logistic gains with finite, actually observed pretarget score features and explicit combined runtime-state + runtime-source anchor. Independent dev acceptance requires adequate family/class variation, improving family-balanced Brier and log-loss over the constant train prior plus per-family wins. Missing or rejected evidence, invalid status or mismatched anchor yields unit gain. Reserve labels cannot participate; artifact checksum and admission verified. These criteria are operational pilot floors, not calibrated statistical certainty. A learned model can be exercised only in the exact-receiver read-only native comparison on predeclared independent reserve families, never automatic live release. Source control weights remain target-blind in `Flat`.

```sh
python -m ziwago.research stepwise --factory my_local_loader:paused_receiver \
  --anchor /private/source.pt --anchor-receipt /private/source-receipt.json \
  --cases /private/train-dev-cases.json --disposable --out /private/pairs.json
python -m ziwago.research calibrate --pairs /private/pairs.json \
  --split /private/split.json --out /private/source-model.json
python -m ziwago.research native --factory my_local_loader:paused_receiver \
  --anchor /private/source.pt --anchor-receipt /private/source-receipt.json \
  --cases /private/independent-native-manifest.json --disposable \
  --calibration-model /private/source-model.json --out /private/independent-report.json
```

`train-dev-cases.json` is an array of `NativeReplayCase` objects (see previous runbook). `split.json` is `{"train":["family-a",...],"dev":["family-b",...],"reserve":["family-c",...]}` with complete disjoint semantic families. The independent native manifest has `capture`, `generation`, `policies` (may be empty for calibration-only comparison). Both independent native inventories must be predeclared reserve, not fit/dev. Family IDs do not by themselves prove semantic dedup. Keep private outputs outside Git.

## 4. Factorial 2×2 and actual small native training fixture

Use `cam_factorial.factorial_policies(ca3_read_iteration, cue_policy)` (CA3-only, cue-only, combined; implicit BASE) and `summarize_factorial` to calculate paired family macro effects and interaction `combined - CA3 - cue + BASE`. Raw independent free responses and actual event/physical denominators are required. No family-bootstrap interval below four independent families. Even positive differences do not grant retention/continued-learning acceptance. For raw CLI manifest name exact arms `ca3_only`, `cue_only`, `combined`, then request `--factorial-summary` (do not mix with calibrated separate arm).

`python -m tools.probes.cam_native_phase2 --seed 17 --out /private/new-tiny.json`.

Actual 2×128 tiny native CPU fixture with stand-in VSA/vocabulary, three short synthetic pairs trained through existing native microtrain, followed by new exact anchor. [Full local experimental receipt](cam_phase2_native_fixture_cpu.json). Seven disjoint capture family labels, 14 target positions, 70 source-arm observations, 168 measured physical ticks including repeated prefix/prefill. Only 7/14 baseline positions eventful; 28/56 pairs scored, 28 missing preserved. Both readout and TDR had 4 train and 3 dev eligible observations; episodic/CA3 had zero eligible rows. **All four calibrators correctly abstained** with insufficient independent train evidence. Calibrated native reserve branch ran four pretarget observations with exactly zero attenuation and no cue intervention. Independent free run under BASE, CA3-only, cue-only, combined: each arm has 2/2 eventless decisions and 0/2 exact completed responses, 8 measured ticks. Actual CA3 policy shortened 14/14 internal calls for its two active arms. No positive baseline competence: zero difference is not successful retention and no quality conclusion. The core/owner state restored exactly across the trials. The raw capture/free distinction is substantive. Increasing learning volume without first diagnosing event delivery may be wasteful; next step independent eventful G3 preflight and matched old/new tasks.

Synthetic builder-row calibration controls (4 train, 3 dev, 2 reserve families): 16/12 eligible rows per source, 32 reserve payloads ignored. Brier .25→.003176 and log-loss .693147→.05801 on illustrative separable synthetic data; reversed dev labels reject every source. This only tests the estimator and abstention, not native utility.

All experiments are fixed-source small CPU fixtures; none accesses user data or G3. No master, pinned prior GPU pilot, active native learning rule, or default model change authorized. Actual native learned gate can only execute in explicit exact-anchor read-only evaluation. No release path.

## Final branch verification

CPU selected contract on final source: **3039 passed, 8 skipped, 15 subtests passed** (234 entries, 129.96 s); 6987 collected, not all executed. 152 CAM tests, 43 new in Phase II. Existing source baseline compared under normal (unarmed) default policy: 27/33 raw digests matched, the six differences are wall-time and process-local apical tensor object/address stamp while inside generation; projected comparison 33/33 after removing only those fields. Complete raw post-evaluation state and wake-tick receipts match. [Parity receipt](cam_phase2_default_parity_cpu.json). Exact native rollbacks separately verified without projection. Source identity `c26a263301885a79ec9875eee8ab3462d888e543b3450632aca352bd57a16ca2`. Hosted CI runs Phase II probes separately and uploads synthetic receipts. No master/real G3 checkpoint, GPU run, or live native release.
