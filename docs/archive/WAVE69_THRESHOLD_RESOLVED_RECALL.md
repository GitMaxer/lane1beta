# Wave69 — Threshold-Resolved Afferent Gain & Replay Signal Survival

**Status:** preregistered read-only native diagnostic; not a production
policy. See [Wave68 native results](WAVE68_NATIVE_RESULTS.md).

Wave68 physically exposed a nonzero paired-consolidation effect under
differential reservoir aging. All 296 matched native FF/AMPA rows changed,
yet only one eventful native logit row changed and no token decision changed.

## New native actuator and comparator evidence

Use an exclusive evaluation-only owner-bound scope. The actual native
direct FF AMPA seam in `Column.step` precedes background, dendritic tree,
recurrence, A1 and basal gain; no second projection and no virtual spike.
Three fixed modes:
- `observe`: return the same conductance object, no actuation.
- `proximal_15`: for a positive actual direct FF input, awake, open prior
  refractory/metabolic latch and ATP >= 0.65, multiply by (1+0.15(1-d/8))
  if prior gap `d = theta - v_s` is in [0,8) mV, otherwise unchanged.
- `uniform_15`: same positive-input, awake, refractory, metabolic and ATP
  admission, but use fixed 15% gain independent of prior gap.

The prior gap uses the adaptive threshold and pre-step soma, **not** the
future effective comparator. Native threshold, A1, release, inhibitory,
chemical, metabolic and refractory dynamics remain untouched. No positive
conductance on zero-input cells. Both gains capped at 15% of native direct
AMPA per cell; not a matched absolute conductance-dose control. Record
actual dose, including speculative execution not attributable to selected
frames. Hyperparameters fixed before any Wave69 results; no target or token
ID in the actuator. Uniform comparison is a larger/equal potential gain
control, not an equal-energy or orthogonal causal test.

At the actual `USNeuronPool.step` comparator before the metabolic latch,
record v_d, v_a, v_s, the **actual** theta_eff, native strict supra predicate
and refractory-open predicate per cell. After latch and before reset record
actual emitted binary spikes and down-mask. Require exact predicate
reconciliation. Observe final basal conductance, NMDA and PV-GABA from
the native column. Never infer the hard comparator from post-reset voltage.
Bound rows and cell samples; never store new checkpoint fields. Align by
actual selected prefix, physical tick, column and cell index, reject
ambiguous/unmatched rows; count missing and unassigned observations.
Quantify FF, basal, dendritic, soma, margin, supra and spike differences,
and compare native decoder decisions and margins on matched prefixes.

## Experiment

Keep complete Wave68 schedule and six real 512-tick holds (3632 experiment
physical ticks per seed, excluding fixed anchor training). Stock/aged intact
and paired reversal use the same certified preceding replay support.
Add read-only `observe` in all six delay endpoints and both gain readouts
only from the three aged endpoints (awake-hold intact, replay intact,
replay paired reversal). For aged specificity intact require passive
instrumentation to match the plain native repeated panel exactly; every
gain panel restores exact native durable export. No new physical training,
sleep, replay, threshold changes or weight updates. Same 4 train / 6
protected cases and primary 19/20, replication 29/30. Physical ceiling
8192, evaluation ceiling 49152, wall limit 1500s.

Compare same-gain paired intact and reversed states to distinguish changes
in memory coupling from gain alone; separately compare each mode against
its own observe baseline and observe-only stock vs aged paired conditions.
Meaningful gain must be evaluated using actual dose and changes in matched
cell-level and downstream evidence: no arbitrary claim of improved quality
if only conductance or voltage changes. No requirement to improve recall,
no selection or tuning on protected prompts; report adverse decisions,
null proximal doses and unmatched phase/trace outcomes. Any eventual durable
policy requires follow-up at larger independent cohorts.
