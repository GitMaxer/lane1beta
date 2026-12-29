# Sleep and stability study

This protocol extends the [sequential experiment](README.md) on an isolated
4 × 256 native ZiwagoOrganism with the Coincidence SLL. Its integrated sleep
callbacks are installed by the normal outer runtime. No checkpoint is opened
or published. The production route never imports this experiment.

## Fixed first experiment

Use the public GPT-2 BPE assets, seed 1877, A360 then B240 with the compensated
training policy. This is the intermediate dose at which both skills were
measurable in the prior experiment. It is an exploratory choice. The outcome
on a new seed is still unknown. The two stages use the same balanced lessons
and 120-tick waves. Score both groups freely at the first boundary, before
sleep and in every continuation. Do not select a dose using the new data.

1. For each of eight training questions store real, eventful decoder reads
   that had native training credit. Treat the color and EOS as separate
   positions. Dropped events stay in the log. Keep the same number of most
   recent observations in each of the 16 groups, at least two per group.
   No free-generation observation or heldout item enters this bank.
2. Within each group subtract its mean. Remove the span of the five target
   centroids from those residuals. The leading right singular vector is the
   drift direction. The axis intervention uses the existing native
   `set_decoder_axis` to project this direction out at the readout, preserving
   the target centroids to numerical tolerance. Cortical activity remains
   observable. Training variance along that direction is an in-sample measure.
3. For replay use the existing full-vocabulary cross-entropy fit with 0.1
   regularization and at most 40 L-BFGS iterations. It preserves every unseen
   column, including them in the denominator. Cap movement at 50% of the
   source norm of the active block. Joint replay fits the projected reads.
   This is an experimental supervised update on stored traces. Its compute is
   separate from simulated time and from the native hippocampal SWR gate.
4. Request one real sleep bout with the standard physiology and split one
   tick before the earliest possible REM onset. Restore this same NREM
   snapshot and the outer runtime for native, axis, replay and joint arms.
   Run the original hook first, then the designated update once at the
   NREM-to-REM transition. Verify actual wake, equal durations and restoration.
   Preserve native gate rejections and the measured cortical transfer.
5. Restore the pre-sleep state and give it the same number of awake ticks
   with zero input and monitored weights frozen. Measure before and after the
   joint correction. This controls for elapsed ticks and a wake-time fit.
   It cannot distinguish every intervening physiological change.

Primary outcomes are exact native content followed by learned EOS on each
family and the same answers retained from before sleep. The prior 6/8 per
family and 3/4 heldout screen remains provisional and requires an initial
8/8 on the first family. Count both colors of each object. Both native and
joint sleep also face 16 alternate wordings. Report silence separately.
Compare onset vector distances only on jointly eventful cases. Report both
raw and actually deployed representations. A projected distance can shrink
by construction. No screening outcome activates an intervention by default.

## Calibrated follow-up and matched wake controls

The first AB trial improved B at the cost of A with the supervised fit.
Its quiet control also froze learning and applied the fit at the end.
The following **exploratory** follow-up uses AB again, seed 1877, after
observing those results. The historical v1 runner is pinned at `20f2dc8`.
The v2 reader accepts both schemas and never infers missing v1 evidence.

With `--calibrate`, read the eight training questions once at the last
awake boundary. Use native prefill and check the first feature against
the ordinary free read. For the STOP read use the teacher's correct
prefix, including when a free answer would have been wrong. Record the
scout and teacher costs, then restore the owner. Heldout prompts and
transfer items are never used to fit, calibrate or admit a step.

- Protect the span of these eventful reads in addition to the five
  training centroids. Give each fresh event the same multiplicity as its
  corresponding archived group. A repeated row is one observation.
- After the norm cap, test fractions 1, 1/2, 1/4, 1/8, 1/16, 1/32 and 0
  of the proposal. Take the first that preserves at least half of *each*
  positive calibration margin. Score full-width candidate copies one
  FP32 vector at a time. Verify the same margins on the installed decoder.
  A zero fraction skips the projector write. This protects the measured
  training features only. A future query may produce different features.
- Verify byte hashes of unsupported columns. Log the strongest untouched
  rival and margin per fit row. `fit.loss_after` is the optimizer's uncapped
  FP64 proposal. `fit.installed.loss` uses installed FP32 row scores, with
  the NLL sum and 0.05 times squared movement accumulated in FP64.
- Record phase, ATP, zonal adenosine, acetylcholine, load and eligibility
  at baseline, fork, update and end. Report per-bout tagged transfers,
  their native event locators, SWR admission and SWS transfer separately.
- Start ordinary zero-input wake from the pre-sleep owner. Keep the same
  learning flags and native plasticity rules, with no training or
  hippocampal override. At the same relative tick as the REM transition,
  after modulation and before cortical processing, do either the sham
  or the joint update. Both share the preceding awake snapshot. Abstain
  if wakefulness or eligibility diverges. No artificial wake clamp.
  Keep both original frozen controls as distinct comparisons.

The v2 output distinguishes STOP after a mismatched prefix from genuine
correct-prefix STOP. It keeps free onset and eligible STOP margins. A
failed first-family 8/8 acquisition screen cannot become a retention
success later. The order reversal is a stress test, not a second seed.

The [measurement report](../../../reports/research/native_sleep_stability/README.md)
contains both orders and the four complete logs. The reverse-order v2
check used the same settings, without changing the dose, thresholds or seed.

## Run

Allow one heavy process at a time under the repository resource limits.
Use a fresh output path and a public asset root as in the parent protocol.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tools.probes.continual.sleep --assets ROOT --order AB --seed 1877 --out sleep-ab.jsonl
python -m tools.probes.continual.sleep --assets ROOT --order AB --seed 1877 --calibrate --out sleep-ab-calibrated.jsonl
python -m tools.probes.continual.sleep --assets ROOT --order BA --seed 1877 --calibrate --out sleep-ba-calibrated.jsonl
```

The runner writes only measurements. It requires the complete native cycle,
four matched sleep branches, wake controls and an exact final rollback.
The incomplete journal of an interrupted run cannot certify a result.

## Audit

The standalone reader checks the five lesson schedules, eventful positions,
balanced selection, SWR and phase receipts, fit budgets, native decisions,
paired duration, quiet control, panel restores and final rollback. It trusts
the recorded features and optimizer receipts. It cannot reconstruct the
physical vectors or refit the model from hashes.

```bash
python -m tools.probes.continual.sleep_audit --table sleep-ab.jsonl
python -m tools.probes.continual.sleep_audit sleep-ab.jsonl
python -m pytest -q tests/test_continual_sleep.py
```

When both matched wake controls complete, `paired` reports common and
exclusive successes, changes in text and the number of matching raw onset
hashes for each sleep–wake comparison. The `same_intervention` flag checks
tick, type, axis and both projector hashes. Match the complete decisions
when interpreting these contrasts. Identical text can hide a missing EOS.
The field is null if only frozen controls are available or the runner abstains.

The JSON includes membership of the common eventful subset. For an onset
vector x before sleep, y at wake and projection P, the three L2 distances
are raw (y versus x), projected (Py versus Px) and deployed (Py versus x).
P is the identity when the intervention does not install an axis. The first
two compare like coordinate systems. The third measures the actual change
seen by the decoder. Scores always include missing events in the denominator.
