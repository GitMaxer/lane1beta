# BLUE — Noninterventional native burst comparator localization

## Scope and physical parity

Separate fixed instrumentation replay of completed availability ladder owners 13611/13617, not new intervention: first FIT and HELD source per owner, factors .25/1/1.25, all six previously defined arms (AB/BA/shuffled AB/BA/static/base), four ticks. **288 verified actual committed physical ticks**, 74 full+dynamic/RNG rollback checks, 72 named full W audits, exact original supplied/relay/router/spike/combined/mesh/chemistry arrays in all replay windows; 2 outside full SHA parity. Actual observed cortical pyramidal spike arrays match corresponding physical zone spikes. No token, target, requalification, changed phase cue or production edit.

Scoped wrapper around each actual disposable cortical column's existing guarded pyr.step callable (not other neurons). Observe real basal AMPA input argument (combined basal drive, including recurrent term), NMDA, GABA, tonic i_ext, pre-step refractory/ATP/ADO/membrane state and actual returned v_s_pre_reset, theta_eff, v_d, v_a, s. Request existing ephemeral capture_refractory_dwell diagnostic. Native raw supra/comparator and refractory counts are authoritative and may precede metabolic latch; returned v_s_pre_reset can be clamped by that latch, so raw counts are not inferred solely from its margin. Full lossless FP32 receipts retain real per-neuron inputs/outputs and code-produced dwell summaries.

## What the actual comparator does

For each owner, factor, tick: 2 sources×6 arms×256 observed cortical cells=3072 observations. Every observed relevant cortical pool step captured. Raw supra, refractory-blocked, metabolic-blocked and emitted counts from native diagnostic.

| Owner | Factor | Tick1 supra | Tick2 supra = emitted | Tick3 supra = refractory blocked | Tick4 supra = refractory blocked/expiring |
|---|---:|---:|---:|---:|---:|
|13611|.25|0|2826|912|912|
|13611|1|0|2886|912|912|
|13611|1.25|0|2887|912|912|
|13617|.25|0|2759|912|912|
|13617|1|0|2818|912|912|
|13617|1.25|0|2831|912|912|

At ticks3/4 the supra population was completely refractory-blocked; tick4 all912 expiring, still no emitted event before decrement. Remaining2160/3072 were below threshold. Tick1 genuinely subthreshold, pre-refr zero. Metabolic gate was enabled in every observed pool step, but **zero raw supra metabolic blocks** in this experiment; does not establish that metabolism has no other effects. The missing bins arise from a mixture of shared subthreshold and refractory populations, not a pure all-neuron refractory latch. Raw supra counts are not necessarily additive with all possible blockers in a general regime.

Typical measured comparator margin (v_s_pre_reset−theta_eff, mV) in actual returned output:
- tick1 −8.76..−8.83 median, first event absent;
- tick2 +0.868..+1.009 median, 89.8–94.0% of observed cells emit;
- tick3 ~−19.82 median with positive-tail supra refractory cells;
- tick4 ~−5.00 median with positive-tail supra refractory expiring cells.

Actual tonic i_ext is 1.5 throughout as stock column.py specifies; measured basal median tick2 7.03–7.17. **Observation, not a causal isolation of tonic current.** Actual base amplitude .25→1.25 changes conductances but weakly moves the common comparator margin at the eventful tick.

| owner | AB/BA tick2 median abs basal delta | AB/BA tick2 median abs margin delta (mV) | max abs phase margin delta | .25→1.25 median abs margin delta |
|---|---:|---:|---:|---:|
|13611|.00546|.00251|.03494|.05279|
|13617|.00679|.00432|.04425|.06006|

Medians compare corresponding observed same-source neurons across matched active zones. At tick2 typical phase modulation is two to three orders smaller than shared +0.9–1mV margin; this explains why increased distinct router/Mesh directions rarely change binary outputs. Rare much larger margins later can occur from different spike/reset histories (not unique phase-sensitive learning). The result identifies an actual shared threshold/availability bottleneck but does not prove which physiological current causes it.

## Recommendation

Separate prospective causal comparator test at actual guarded pyr.step call, not direct overwrite of theta/refractory state: matched phase geometry and router dose, compare independent existing threshold shift and tonic input reduction, choose only from FIT/CAL nonsaturated multi-bin opportunities. Validate actual v_s−theta_eff and raw comparator partition with matched shuffled/static controls and full rollback. Separately test natural extension beyond tick4, allowing the recorded expiring supra population to reopen in ordinary dynamics, compare equal physical budget repeated short windows; no refractory reset. Do not equate any recovered event with semantic understanding.

Reproduce from workspace outside checkout using exact overlay and CPU caps:
```bash
PYTHONPATH=/path/to/hmt14-overlay:/path/to/deps:/path/to/checkout \
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 python -m experiments.knowledge_core_unification.blue_operator_engine.native_burst_localizer \
  --assets /path/to/blue17_assets --source native_phasor_availability_evidence.xz \
  --out native_burst_localizer_evidence.xz
```
Full actual per-neuron arrays and comparator counts in native_burst_localizer_evidence.xz. This supplemental 288-tick ledger is separate from amplitude ladder's14,424 ticks; no double counting or retuning of its negative result. No production/source state edits.
