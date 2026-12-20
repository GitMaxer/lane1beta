# Chemistry and language module training (2026-11-20)

## Design boundary

Chemistry is a dynamic control system, not a language knowledge bank. `OrganismPhysiology`
continues to own the changing DA, ACh, NE, 5-HT, energy, and sleep state. Training
weights remain in their language modules. Every isolated module-training arm keeps
the same live chemistry and receives its DA/ACh/ATP gates; `chemistry` is therefore
not a selectable content-training module.

The chemistry-state-to-feature and state-to-actuator maps remain explicit and
inspectable. In addition, the current code has a learned 4×3 relative pathway
policy over readout, spiking, and PC evidence. It receives local next-token CE
updates; it has no separate reward target for the *correct* modulation. Treat it
as a trained controller whose held-out benefit is still unproven, not as a fixed
mapping or as a validated improvement.

## Live actuators

* **Learning:** `f_mod` gates the language readout update and PC learning rate;
  `SpikingLanguageLoop.learn` passes ACh and phasic DA into cortical apical error
  injection; the synapse receives the third factor through the live organism
  context. BA44's observed-connector update now scales its local learning rate by
  `f_mod` and the pair's quality hint.
* **Generation:** state-relative ACh/NE gains scale the dendritic and spiking
  evidence separately; DA/5-HT scale the PC evidence relative to those pathways;
  NE changes the TDR proposal budget; 5-HT applies a bounded EOS logit bias.
  Conflict arbitration continues to use its own ACh/NE/5-HT thresholds.
* **Telemetry:** `last_chemistry_actuation` records gains, actual max logit deltas,
  the selected TDR budget, EOS bias, and whether EOS bias changed argmax. This
  prevents a non-unit gain from being reported as an effect when its input channel
  is zero. `training_modules` and `module_updates` record each training arm.

`chemistry_actuation_enabled=False` is the causal control: it holds transmitter
axes at physiology reference values, suppresses phasic DA/hippocampal and limbic
DA output, disables volume/extended-chemistry actuators, and sets zonal adenosine
to zero at the cortical interface. It retains measured ATP, natural sleep/awake
gates, and interoceptive homeostasis. The chemistry state still evolves and is
reported. Raw and applied plasticity gates are reported separately. Use
`--no-chemistry-actuation` for a matched training/evaluation arm.

At the reference chemistry state all relative gains are 1 and the EOS bias is 0.
The old positive scale on the whole readout remains argmax-invariant by itself;
the active decision effect comes from relative pathway weighting, TDR candidate
budget changes, and the EOS offset. Fresh untrained SNN features can still be zero,
so the cortical pathway has no effect until it has acquired nonzero features.

## Training scopes

`train_wave_with_neuromodulator_reward(..., training_modules=...)` accepts:

* `dendritic` — 8192-branch response and episode readout;
* `spiking` — local spiking token projector and apical cortical credit;
* `pc` — counterfactual Predictive Coding readout;
* `ba44` — connector transition columns learned only from connector surfaces
  observed in gold training text;
* `onset` — stimulus-to-response onset and optional n-gram transitions;
* `hippocampus` — episode provenance and hippocampal credit/replay path;
* `chemistry_policy` — local next-token CE updates to relative pathway gains;
* `joint` — all seven scopes (default).

Language vocabulary setup is shared for the dendritic, PC, and spiking readouts.
BA44/onset/hippocampus-only arms do not add random target-token columns as a side
effect. Frozen modules remain available as read-only evidence during training.

`tools/run_language_module_sweep.py` runs each isolated scope and `joint` from the
same seed and optional source checkpoint, in separate output directories. Add
`--include-chemistry-control` to train a `joint_chemistry_off` comparison. Use a
small, leakage-checked curriculum first; the full corpus has a measured cost of
roughly 74 seconds per record on this machine (`TRAINING_AND_CORPUS_2026-11-16.md`).
All heavy runs still need `tools/limited_run.py`. Outputs must go to a writable
workspace directory, not the read-only `Produce` junction.

Compare held-out token error/NLL, EOS correctness, syntax PUSH/POP metrics, accepted
module update counts, chemistry actuations, latency, and peak memory. A module is
not considered useful because it updated weights; its isolated arm must improve
held-out behavior over the identical baseline, and the joint arm must be compared
against both baseline and individual arms.

## Limits

The connector learner trains BA44's connector-transition matrix; it does not
supervise the full syntax frame state or PUSH/POP policy. Chemistry still has a
hand-authored state-to-actuator map alongside the learned relative-path policy.
The 2026-11-20 joint run and chemistry-policy pilot, with negative generation
results, are recorded in the addendum below and in
`runs/module_sweep_joint_ba44full_20261120/REVIEW_20261120.md`. This was not a
complete seven-arm isolated-module comparison.

## Addendum: source-level wiring audit (2026-11-20)

### Language retrieval and DualHippocampus are separate paths

The standard free-run path is `GenesisOrganism.generate_response()` →
`pure_neural_generate_response(use_ngrams=False)` →
`_language_token_distribution()`. Direct word candidates come from the
language `DendriticPlateauMatrixReadout`/TDR. Its apical episode reader is gated
by `apical_feedback_enabled`. `DualHippocampus` is a separate organism module:
its live tick performs episodic recall and can modulate phasic DA, but its
`predicted_next` is not added to token logits. The only wired path from
DualHippocampus language episodes into the language apical bank is gated SWR
replay through `imprint_apical_replay()`.

### Historical SWR gate mismatch — corrected in the current runtime

The initial callback called SWR only on NREM→REM, after recovery required
`process_s <= 0.25`; `DualHippocampus.sleep_cycle()` requires adenosine at least
`0.55`. The initial report's `adenosine=0.1083`, `ACh=0.7513` therefore showed
both gates closed. This was a real wiring/timing defect in that version. The
current callback samples and attempts SWR during NREM and runs hippocampal REM
recombination separately on NREM→REM; see the measured addendum below.

`apical_feedback_enabled` defaults to false and is enabled only after a replay
produces a nonzero apical update. A skipped SWR therefore leaves the
DualHippocampus episodic store without a live language-token feedback route,
even though its ordinary tick and episode storage are wired.

### Isolated training boundaries

`training_modules` scopes explicit update branches, but the modules learn
different objects:

| Scope | Actual update | Wiring limit |
|---|---|---|
| `dendritic` | Batched response/position readout updates from gold next-token targets | Requires all token positions to pass the live plasticity gate |
| `spiking` | Local token CE projector update plus apical error injection into active columns | If spike/L5 features are zero, the projector outer-product update is zero; apical synaptic credit may still be nonzero. `total_updates` counts attempts, so inspect feature and update norms too. |
| `pc` | Counterfactual candidate CE update, extending the candidate list with the gold target when absent | The extra target column makes training possible but does not mean retrieval proposed it |
| `ba44` | Gold-surface connector transition columns | PUSH/POP action weights come from the UD asset; this branch does not update them |
| `hippocampus` | One stored episode per training pair plus replay/provenance metadata | Fast state refresh is every 8 owner ticks; episode-end credit could store an earlier prefix. Training now forces one refresh at the final target position in hippocampus-only mode. |
| `chemistry_policy` | Normalized local next-token CE update to zero-sum relative path gains | Learns which current pathway logits help the target, not a separate biological reward policy; the 20 November A/B did not show an argmax change from the learned policy |
| `onset` | Pair context and onset/bigram tables | Standard free-run sets `use_ngrams=False`; onset pair tables are used by the optional n-gram path, while `w_stimulus_to_onset` has no read site in the current token generator |

`spiking_token_updates` alone is not evidence that the SNN learned a usable
readout. The training report exposes nonzero-feature count and readout-update
norm; read those alongside the update-attempt count.

### Change made and next code task

The hippocampus-only training path now requests `force_hippocampus=True` on its
final response/EOS context before `record_credit()` stores the episode. This
preserves the one-tick cortical inference path and does not enable cortical
plasticity. `python -m py_compile ziwago/organism/flat.py` passed. No pytest or
additional model sweep was run.

Next code task: inspect the empty REM dreamer input and decide how validated
world-graph edges should be produced on the v20 path. Keep the zero-spike BA44
source trace and per-module training signals ahead of another behavioral
comparison.

## Addendum: measured NREM/SWR/REM path and remaining gaps (2026-11-20)

The focused full-cycle report is
`runs/swr_nrem_gate_probe/swr_nrem_full_cycle_20261120.json`. It reached REM
after 2,000 NREM ticks. The global adenosine gate (`s.ado`, an alias of
`process_s`) was open for 156 ticks; the ACh gate (`ACh <= 0.40`) for 1,946;
both overlapped for 102 ticks, from 54 to 155 ms after NREM entry. SWR ran once
at 54 ms, replayed 4 language episodes, and wrote 152 apical updates across
4,864 rows with zero skipped updates. `apical_feedback_enabled` became true.
The loaded process peaked at 4.61 GB under the 6.74 GB limiter cap.

The same cycle reached hippocampal `rem_recombine()` and returned
`semantic_bridges=992`, `rem_chimera_similarity=0.1087`, and
`interleaved_pairs=0`. `semantic_bridges` is the current count of hippocampal
graph links above threshold, not links newly written in this sleep. The
similarity is the average absolute cosine of selected EC episode pairs; it is
not a cortex-update count. `interleaved_pairs` counts fresh↔old hippocampal
pairings. A first REM with all-fresh episodes has zero such pairs; the
small-state test confirms the next cycle produces them after fresh episodes
meet consolidated ones. The metric does not establish cortical interleaving.

Production does not pass `cortical_bridge_fn` to REM recombination, so REM
chimera updates do not reach cortex. The measured cortical writes were the four
individual SWR language episodes only. Runtime telemetry now exposes
`rem_cortical_bridge_connected=false` and zero REM cortical writes; this field
was added after the measured full-cycle report was captured.

The independent REM dreamer was called but had no graph comparisons:
`graphs_registered=0`, `pairs_compared=0`. `_rem_dream()` reads only asserted or
verified `world_graph.edges` grouped by source family. The v20 checkpoint
loader restores the saved graph but does not populate it from authority
records; parsed-knowledge ingestion is currently called only in the legacy
checkpoint branch. This makes missing/insufficient v20 graph input the leading
source-level explanation, while the original run did not record edge counts.
New telemetry reports input/eligible edges and families so the next live
report can distinguish an empty graph from filtering or graph-cap effects.

The synthetic similarity control in
`runs/swr_nrem_gate_probe/rem_chimera_baseline_20261120.json` was a poor proxy
for trained EC geometry: its 24 banks of 20 independent standard-normal 64-D
vectors gave `0.0964 ± 0.0185`, while the positive control with one shared
prototype plus `0.05` Gaussian noise gave `0.9974 ± 0.0005`.

The real-code comparison is in
`runs/swr_nrem_gate_probe/rem_real_episode_null_20261120.json`; its read-only,
hash-verified `mmap` probe reloaded only episode tensors from the checkpoint,
without restoring or mutating the organism. It found 20 valid episodes, all
`epoch=0`, and no old episodes. Thus this checkpoint's `interleaved_pairs=0`
is confirmed as a cold-start cohort, not a failed cross-epoch replay attempt.
Recomputing the ten selected pair cosines gave `0.1086529`, matching the full
cycle's rounded `0.1087` within `0.00005`.

On these same real EC codes, 1,000 random-pair banks gave mean `0.1548`, SD
`0.0394`, and 5–95% range `0.0957–0.2236`. Restricting the null to pairs with
different winning concept cells gave `0.1454 ± 0.0370`, range
`0.0888–0.2057`. All ten production-selected pairs have different winning
concept cells. This follows the selector's hand-coded score: +20 for a
different concept cell, +12 for a different episode epoch, plus index distance
and half the absolute error. The low similarity can therefore arise from the
pair-selection heuristic itself; it is not evidence that REM learned a latent
relation.

The stronger shuffled-order null permuted the order of those same real records
and reran the exact selector 1,000 times. Its mean was `0.1638`, SD `0.0359`,
and 5–95% range `0.1038–0.2228`. The observed value is on the low side, but the
lower-tail empirical `p=0.0809` and two-sided `p=0.1618` do not establish a
reliable departure from the null. The current score is not sufficient evidence
to train cortex on REM chimeras. A stronger comparison needs fresh and old
cohorts from the same checkpoint lineage and a prespecified real-code shuffle.

The expanded all-pairs probe removes the production ten-pair selector from the
primary EC-similarity summary. In the chemistry-policy checkpoint, all 190
unique pairs scored `0.1526 ± 0.1211` (5–95% `0.0166–0.3789`), versus
`0.10865` for the ten selected pairs. A separate joint-run checkpoint scored
`0.09108 ± 0.07157` over all 190 pairs, versus `0.07394` selected. Both
checkpoints have 20 fresh and zero old episodes. Exact results and selected
pairs are recorded in
`runs/swr_nrem_gate_probe/rem_real_episode_allpairs_main_20261120.json` and
`runs/swr_nrem_gate_probe/rem_real_episode_allpairs_joint_20261120.json`.
In both small checkpoints, the ten selector slots contain only nine unique
unordered pairs: episodes 3 and 19 are selected twice in reversed order. The
512-episode checkpoint has ten unique selected pairs. The selector's effect
has no fixed direction: the selected mean is below the full-bank mean in the
two small checkpoints and above it in the 512-episode checkpoint.
These all-pairs distributions are descriptive censuses of each finite memory;
the 130,816 pairs reuse episodes and are not independent samples.

The selector-independent response check over all 190 pairings in the
chemistry-policy checkpoint found weak EC-cosine/target-token-Jaccard
association (`rho=0.0883`, permutation `p=0.1668`). Leave-one-out nearest-
neighbor response Jaccard was `0.0886`, against random-neighbor `0.0827`
(`p=0.2258`). The joint checkpoint gave `rho=-0.0229` (`p=0.6274`) and
nearest-neighbor `0.0763` (`p=0.8322`), against random `0.0826`. Neither shows
reliable response predictability.

The largest inspected intermediate checkpoint contains 512 fresh episodes
and zero old episodes. Its all-pairs probe covers 130,816 unique pairs with
absolute EC cosine `0.10034 ± 0.07548` (5–95% `0.00788–0.24553`); the
production selector's ten pairs scored `0.14054`. The exact shuffled-order
selector null gives two-sided `p=0.0799`, so this remains inconclusive. This
older snapshot's selected pairs are all unique and cross concept cells; it has
no response-token labels. Results are in
`runs/swr_nrem_gate_probe/rem_real_episode_allpairs_512_20261120.json`.

The production implementation still chooses at most ten pairs. All-pairs
values are a separate diagnostic, not an inference-time or consolidation
change. Across the three inspected checkpoints no real fresh/old cohort is
available. The code increments episode age after REM and gives newly stored
waking episodes epoch zero; the relevant cohort must be captured after a
completed REM, subsequent wake encoding, and before the next REM. Until then,
keep `cortical_bridge_fn` disconnected.

## Addendum: live cortical synapse sleep wiring (2026-11-20)

The active `SparselyGatedCorticalMoE` columns use `GenesisSynapse` with real
two-timescale weights: `w_fast` and `w_slow` both contribute to the effective
weight. Wake learning writes to both. A tagged replay-capture path is also
connected during NREM, but it is narrow: `IntegratedOrganism.record_credit()`
queues the active columns and their feed-forward pre-activity; when a queued cue
is replayed in NREM, only that column's `w_ff` calls `consolidate_tagged()`.
The default transfer fraction is `0.1`; tags must match the replay cue. The
existing cumulative `replay_synapses` counter still reports matching synapses,
not transferred weight magnitude. The new per-cycle `cortical_tagged_replay`
report adds requested/applied transfer L1. This path still does not cover
`w_fb` or `w_rec`, and its replay records are not linked to fresh/old episode
epochs.

`CorticalHierarchy` remains archived. The live v20 transition now calls
`SparselyGatedCorticalMoE.consolidate_sws()` directly on the active columns;
the separate readout downscale and CA3 repair remain in the same SWS hook. The
legacy helper named `execute_sws_synaptic_homeostasis_and_pruning()` still
does not prune `GenesisSynapse.mask`.

The column-level `structural_plasticity()` routine can still perform both
operations for explicit legacy callers. The live wake path no longer mutates
synaptic masks. The active MoE sleep contract is: SWS transfers fast weights to
slow weights and prunes weak existing mask edges, with sprouting disabled; REM
forms new recurrent links from stored co-activity traces for actual fresh↔old
episode pairs. Per-cycle reports distinguish requested/applied transfer,
removed/created edges, and REM pairs skipped for missing traces.

New language payloads also store one post-activity vector for each active
column, captured at episode credit time. Older episodes lack those traces and
are reported as unavailable for cortical REM sprouting; they remain usable by
hippocampal REM. `cortical_bridge_fn(chimera_ec, error)` stays disconnected:
the mixed EC vector has no token-aligned target and does not meet the active MoE
recurrent-synapse contract.

The three inspected v20 checkpoints all had `epoch=0`; no authentic mixed
fresh/old cohort is available for the final real-cohort validation. Unit tests
can verify phase separation and telemetry, but they cannot replace that
checkpoint-level test.

### Live phase implementation

`ZiwagoOrganism._on_sleep_phase("nrem", "rem")` now invokes
`core.moe_cortex.consolidate_sws()` once per completed NREM phase. It visits all
live columns and their `w_ff`, `w_fb`, and `w_rec` synapses. Each synapse moves
fast weight into slow weight, then applies weak-edge pruning with sprouting
disabled. The old awake high-error structural-growth call was removed, so
awake updates no longer mutate these masks.

REM consumes the actual fresh/old episode index pairs returned by
`Hippocampus.rem_recombine()`. For each pair, it uses the old column activity as
the recurrent input and the fresh activity as the recurrent target. Growth is
limited to absent, co-active `w_rec` edges, the configured density ceiling, and
64 new edges per column per pair. REM does not prune. Episodes saved before
trace capture are counted in `pairs_skipped_missing_trace`; their hippocampal
REM updates still run. Traces are optional episode-payload entries rather than
new organism fields, so prior snapshots remain readable without migration.

Per-cycle fields are `cortical_tagged_replay` (NREM's narrow tagged `w_ff`
path), `cortical_sws_consolidation` (requested/applied transfer L1, moved
synapse count, and pruned edges), and `cortical_rem_sprouting` (paired traces,
skips, and created edges). The legacy chimera callback remains disconnected.

Twelve focused tests passed under `tools/limited_run.py` (peak 2.02 GB): the
four new SWS/REM wiring tests plus tagged-replay conservation, hippocampal
fresh/old interleaving, and existing live NREM→REM/SWR checks. No full pytest
suite, checkpoint sweep, or real mixed-cohort run was performed. The bounded
run log is `logs/v20_cortical_sleep_regression_final.log` (5.31 GB RAM cap).

Five focused tests passed under `tools/limited_run.py` (peak 1.76 GB): the
NREM gate calls SWR once and writes the apical bank, first-cycle/second-cycle
interleaving is distinguished, empty dreamer input is reported honestly, and
the graph node cap remains enforced. No full pytest suite or sweep was run.
