# State causality and speech readiness — V2

## Question

Does the organism's current physiological/runtime state affect language generation, and is there evidence for a stable readiness-to-speak mechanism?

## Experiment and scope

The state wave used the same disposable organism construction, cortical/mesh weights, topology, VSA/SLL state and frozen single SLL projector within each seed. After identical native preparation, it applied 0, 4 or 12 zero-sensory physical ticks, then captured or generated the same controlled prompts. This is an intervention on the **whole dynamic runtime state**. Those ticks can change chemistry, short-term synaptic resources, recurrent/route state, eligibility and energy together; the experiment does not isolate a neuromodulator.

This was a reduced lab route, not a loaded production checkpoint: the fixture uses authentic pinned Flat/IntegratedOrganism/MoE/SLL/VSA components at two zones × 32 cells, no n-gram, with TDR disabled and hippocampal pool ablated in the token loop. The fixture starts with a zeroed projector; each reported W is fit from train captures and then frozen for the paired generation/state comparison. Consequently these results test the real event and decoder path under controlled reduced conditions, not the capability of a trained full organism or production memory integration.

All four preregistered seeds now have completed state-0/4/12 dev teacher captures and state-4/12 TRAIN captures; the state-0 TRAIN captures are the original factor-wave records. The remaining state jobs resumed only after the resource gateway reopened. There are no missing cells in this four-seed state matrix.

## Free-generation outcomes

| Seed | 0 ticks | 4 ticks | 12 ticks | Interpretation |
|---|---:|---:|---:|---|
| 20264000 | 1/4 exact; 2/4 first token correct | 1/4; 2/4 | 2/4; 2/4 | One exact-sequence gain at 12 ticks; first-token accuracy did not improve, and an empty dev response remained. |
| 20264001 | 0/4; 2/4 | 0/4; 2/4 | 0/4; 2/4 | No exact-speech recovery across the tested state durations. |
| 20264002 | 0/4; 2/4 | 0/4; 2/4 | 1/4; 2/4 | One exact sequence at 12 ticks, with no first-token change. |
| 20264003 | 0/4; 0/4 | 0/4; 0/4 | 0/4; 0/4 | Fresh events were present, but none selected the correct first token. |

Across all four seeds, the memory-only free-run arm has 1/16 exact at state 0, 1/16 at state 4, and 3/16 at state 12. First-token correctness is 6/16 at every duration; first-token event availability is 14/16 at every duration. The two exact-sequence gains at state 12 occur in seeds 20264000 and 20264002 only.

The controlled outputs are short template-corpus continuations, not evidence of general language ability. Examples at seed 20264000/state 12 include exact `You walk.` and `You run.`, while other prompts repeat or return empty. Seed 20264001 remained repetitive or empty.

### Recorded free-generation strings

Strings are shown in dev prompt order `dev:0`…`dev:3`; empty strings mean no fresh-event token was emitted at the first decoder step.

| Seed | 0 ticks | 4 ticks | 12 ticks |
|---|---|---|---|
| 20264000 | `You walk.` · `You walk.` · `You walk.` · ` ` | `You walk You run` · `You run.` · `You walk.` · ` ` | `You walk.` · `You run.` · `You walk You run They run` · ` ` |
| 20264001 | ` ` · `You walk walk.` · `You walk walk walk` · `They You walk.` | ` ` · `You walk You walk.` · `You walk They walk.` · `They walk walk.` | ` ` · `You walk.` · `You walk walk walk` · `They walk walk walk walk They` |
| 20264002 | `They walk` · `They walk They run` · `They They.` · `They walk.` | `They walk` · `They walk.` · `They They walk. They You` · `They walk.` | `They walk. run.` · `They walk.` · `They walk.` · `They walk.` |
| 20264003 | `. You` · `..` · `..` · `..` | `. walk You` · `..` · `..` · `..` | `.` · `..` · `. walk` · `..` |

## Matched teacher-forced comparisons

- **Correction to the first report:** the earlier `compare_state_vi2.py` output for these teacher captures used each row's `selected` logits. The disposable fixture had zeroed `w_projector`, and the selected capture mode was `span`; those stored SLL logits were all zero. The resulting target ranks/correctness were therefore not valid scores for the trained, frozen W. Physical telemetry and feature-distance fields in those comparison files remain usable, but their decision metrics are superseded.
- `output/rescore_state_captures.py` independently rescored the saved `memory_only` feature vectors through the same state-0 TRAIN-fitted W for both states. It checked the matched corpus plan, same query and pre-intervention physical preparation, same parameter/topology hashes, gold-prefix identity, and event availability. It did not import Torch or launch a model job.

| Seed | Added zero-input ticks | Paired fresh positions | Correct: state 0 → state k | Gains / losses | Target-rank changes | Mean held-out ΔNLL (k − 0) |
|---|---:|---:|---:|---:|---:|---:|
| 20264000 | 4 | 15 | 12/15 → 12/15 | 1 / 1 | 2 | −0.0349 |
| 20264000 | 12 | 15 | 12/15 → 13/15 | 1 / 0 | 1 | −0.0387 |
| 20264001 | 4 | 15 | 9/15 → 8/15 | 0 / 1 | 3 | +0.0142 |
| 20264001 | 12 | 15 | 9/15 → 8/15 | 1 / 2 | 3 | +0.0144 |
| 20264002 | 4 | 16 | 9/16 → 10/16 | 1 / 0 | 1 | −0.0549 |
| 20264002 | 12 | 16 | 9/16 → 12/16 | 3 / 0 | 5 | −0.0346 |
| 20264003 | 4 | 16 | 5/16 → 4/16 | 1 / 2 | 7 | +0.0872 |
| 20264003 | 12 | 16 | 5/16 → 5/16 | 0 / 0 | 4 | +0.0119 |

Aggregate across the 62 paired fresh positions: at 4 ticks, correctness shifts 35/62→34/62 (3 gains, 4 losses), 13 target ranks change, and mean ΔNLL is +0.00332. At 12 ticks, correctness shifts 35/62→38/62 (5 gains, 2 losses), 13 ranks change, and mean ΔNLL is −0.01176. The 12-tick held-out average is modestly positive, but the per-seed effect differs: seeds 20264000/02 improve, seed 20264001 loses one net correct item, and seed 20264003 has unchanged accuracy with slightly worse NLL. This is causal evidence that coupled runtime history can affect readout choices with structural/learned parameters and W fixed; it is not evidence that every seed benefits or that a readiness threshold is stable.

The **free-run** improvement at 12 ticks is a continuation effect, not first-token recovery. First-token correctness and event availability are unchanged in aggregate at all three durations. Seeds 20264000 and 20264002 each add one exact short template at 12 ticks; seeds 20264001 and 20264003 remain at zero. Thus dynamic state can influence later choices, but it does not repair first-token selection or reliably steer every seed toward the target.

## Eventless stop is present in production too

The empty strings are not caused only by a laboratory acceptance rule. The current pinned production route has the same behavior:

- `ziwago/cortex/spiking_language.py:172-183` sets `last_spike_nonzero` from the final zonal Mesh winner (or conservative source-spike fallback) and zeroes the per-tick population input when no final zonal event exists.
- `ziwago/cortex/spiking_language.py:205-223` therefore produces a zero feature vector for an eventless span; `predict()` still returns a full-vocabulary score vector, which is all ties when its feature vector is zero.
- `ziwago/organism/flat.py:4330-4337` explicitly terminates ordinary mesh-only generation with `finish_reason="no_mesh_event"` before choosing an arbitrary zero-logit token.
- `ziwago/cortex/spiking_language.py:309-323` also makes `SLL.learn()` return `loss_status="eventless"` without a local token/readout update or token credit sent to the Mesh. The physical `life.present()` path has already run, so this does not prove that every form of local cortical plasticity is disabled on that training step.

The V2 lab mirrors this production stop. For a first token with no selected zonal event, an empty output is a genuine missing-event failure mode, not a decoder vocabulary restriction or external grounding rejection. This makes the production event-availability condition a real acceptance variable for stable speech, while the seed-0 verb correction shows it is not the only failure mode.

This creates a plausible bootstrap bottleneck: the route refuses to choose a token from a zero event feature, and the token-associated SLL update also requires a real event. The repair target is therefore the upstream generation of informative, correctable events (and its train/runtime match), not removal of the no-event safety check. This is a code-path observation; the current experiments did not test a bootstrap-learning remedy.

## Physiological and chemistry observations

`output/state_chemistry_snapshots.json` was generated from 14 already completed, independently rescored captures; no model, Torch, or learning was run for this analysis. Comparing the final preparation snapshot for seed 20264000:

| Global field | State 0 | State 4 | State 12 | Change 0→12 |
|---|---:|---:|---:|---:|
| ACh | 0.500402 | 0.502792 | 0.507509 | +0.007107 |
| adenosine | 2.19e-8 | 2.26e-7 | 1.26e-6 | +1.24e-6 |
| ATP/lactate field | 0.999976 | 0.999923 | 0.999817 | −0.000159 |
| tonic DA | 0.500000 | 0.500000 | 0.500000 | 0 |
| NE / 5HT | 0.300000 / 0.300000 | same | same | 0 |
| D1-NMDA boost | 1.402678 | 1.402678 | 1.402678 | < 0.000001 |
| D2 flexibility | 0.183163 | 0.183162 | 0.183161 | −0.000002 |

The first-token event-richness values also do not track speech success. Seed 20264001 had 5.50→5.58→5.67 selected event ticks and 11.00→11.17→11.42 spikes across its 12-token train capture at state 0/4/12, yet free-run exact accuracy stayed 0/4. Seed 20264000 had fewer first-token events (2.83→2.83→3.25) and gained one exact sequence at state 12. Calcium, refractory fraction, and measured energy-related fields were near their baseline in these short spans; no refractory accumulation was observed.

The measured global chemistry values show small drift in ACh, adenosine, and energy-related state, while tonic DA, NE, 5HT and most receptor/gain fields are effectively stationary. They do **not** establish that chemistry caused the seed-0 change: the manipulation advances the whole dynamic system, and the changed free-run outcome can arise through any coupled state component.

Seed 20264001 followed almost the same global trajectory—ACh 0.500402→0.502791→0.507509, adenosine 2.43e-8→2.69e-7→1.39e-6, and ATP/lactate 0.999971→0.999912→0.999807—yet stayed at 0/4 exact for all three state durations. Similar measured chemistry change with different output weakens a simple chemistry-only readiness explanation; it still cannot separate chemistry from other runtime dynamics or constructor structure.

## Candidate physical carriers of the state effect

Source inspection identifies multiple coupled forward-state paths, not one proven mediator. `ziwago/core/synapse.py:176` defines effective transmission as `(w_slow + w_fast) * mask * u_syn * stp_gain`. In `advance_time()`, learned weights can remain fixed while `u_syn` continues to recover toward 1 and respond to presynaptic release (`:890-934`). With the asserted 1 ms clock (`ziwago/cortex/column.py:588`) and the `glutamine_rate=1.0` fallback, recovery alone closes 0.80% of the remaining gap over four ticks and 2.37% over twelve; presynaptic spending and the recurrent 2-AG path may change the net value in either direction. Starting per-synapse resources are absent from current V2 traces, so this is not yet a measured explanation.

A second live carrier is the astrocyte. Each `CorticalColumn.step()` calls `astro.step(out.s, ne, dt)` and applies its returned gate to FF/FB/REC synapses, then applies the astrocyte-derived dendritic `theta_ca` shift (`ziwago/cortex/column.py:843-847`). The gate is `clip(1 + gamma_gli*tanh(ca/theta_ca), 1, 1.5)` (`ziwago/cortex/astrocyte.py:105-106`); idle advancement decays/diffuses Ca and reapplies both synaptic gain and dendritic shift (`column.py:1088-1092`). Thus zero-sensory ticks can still alter a forward synaptic gain and dendritic excitability while learned weight hashes stay fixed. Their magnitude and sign in the actual state captures are unmeasured.

There is also a recurrent endocannabinoid path: after an integrated cortical step, `IntegratedOrganism._distribute_volume_fields()` refreshes `column._vol_eject` from current Ca/spikes (`integrated.py:979,1280-1307`); on the next column step, this field multiplicatively lowers `w_rec.u_syn` before recurrent drive (`column.py:627-630`). The existing captures do not record that field or pathway-level resources. Therefore the whole-state result cannot be labeled a `u_syn`, astrocyte, chemistry, or 2-AG effect.

The next decisive protocol should record, at preparation end and after each added tick, FF/FB/REC `u_syn`, `stp_gain`, astrocyte Ca and dendritic `theta_ca`, plus the 2-AG eject summary. Then use disposable same-seed branches from one identical post-preparation snapshot: normal state evolution versus an intervention freezing/restoring one named carrier at a time during the first-token dwell, with every other branch field and RNG identical. Start with `u_syn`; isolate astrocytic synaptic gain and dendritic threshold separately before testing their combined path. Compare actual event quality, decoder scores and free-run trajectories. The current immutable protected route does not expose these interventions; this is a follow-up lab protocol, not an accepted mechanism or production patch.

## Answer and decision

1. **Does state matter at all?** Yes. Across four matched seeds, state changes held-out target rank on 13/62 paired positions at both 4 and 12 ticks while learned/structural parameters and W remain fixed.
2. **Does the experiment show a useful, reproducible state benefit?** There is a modest positive aggregate at 12 ticks (35/62→38/62; mean ΔNLL −0.01176), and two seeds gain an exact short continuation. It does not replicate as a per-seed benefit: seed 20264001 worsens and seed 20264003 has no accuracy gain; all seeds retain the same first-token accuracy across durations. Therefore the effect is real but not yet a stable readiness mechanism.
3. **Is a stable physiological readiness gate justified?** No. Neither a fixed wait duration, ATP threshold, chemistry threshold, nor event-count-only rule has replicated evidence. The Diversity Evidence Clock is now tested live and its K=2/D=3 rule reduces held-out readout quality.

Do not implement a production wait gate, change physiology, or train the ledger from these results. Keep readiness as telemetry only. The reciprocal MoE/VSA axes and the native-span SLL axis are now complete; their results are summarized below. For a later readiness claim, compare a frozen seed under state 0/4/12 using multiple prompts, record the full dynamic-state fingerprint, and require replicated matched target-score and free-run improvement. Isolating chemistry requires a separate controlled intervention; the present data cannot supply it.

## SLL constructor-axis source audit

`output/audit_sll_axis_bypass.py` checks the current source path and records source hashes in `output/sll_axis_bypass_audit.json`. `route_innovation.py` builds `memory_features` from `SpikeMemory.consume(physical, mode)` and, for the `memory_only` branch, substitutes that vector for the result of `SpikingLanguageLoop.cortical_features`. `SpikingLanguageLoop.predict()` then applies the fitted projector directly to the replacement. `SpikeMemory` reads only captured frame tick IDs, zonal spikes, and selected source. Thus SLL mesh-vector/temporal encoders do not affect this representation's values or logits. The original prediction call still computes a feature before it is replaced, but only its physical event gate is retained; that gate depends on the frame sources, not SLL E/T. This is a source-derived no-op for the selected axis/readout pair, not a claim that the SLL axis is globally irrelevant: the native `span` arm traverses those encoders; `raster` also replaces the native vector with a physical-frame feature.

## Diversity Evidence Clock crossover

The clock-only free-run protocol uses the same four seeds, ordered-residual prompts, `memory_only` readout family, target vocabulary, and a TRAIN-fitted head for each clock. It compares the full system (clock plus clock-matched readout), not a pure fixed-W intervention: fixed17 is 1/16 exact and 6/16 first-correct; `two` is 0/16 and 2/16; `diverse` K=2/D=3 is 0/16 and 0/16. The exact free-run strings are retained in job rescores 12/16/20/24 and 72/74/76/78/80/82/84/86.

To isolate the physical representation change from refitting, four-seed held-out teacher captures at `two` and `diverse` were scored offline with the exact same fixed17 TRAIN W for that seed. No target was used to build features or fit a head; paired scoring verified the same target IDs and used targets only for scoring. Across 61 common fresh positions, `two` has 2 paired gains and 28 losses, mean ΔNLL +0.31158 and Δrank +1.1967. Across 62, `diverse` has 4 gains and 24 losses, mean ΔNLL +0.22721 and Δrank +1.0323. Every seed's mean NLL worsens under both clocks. The full per-seed result, IDs, runtime ticks and hashes are in `output/clock_fixed_w_teacher_comparison.json`; the offline rescorer is `output/rescore_clock_fixed_w.py`.

The current quota can shorten acquisition but does not preserve the trained readout's information. It is not a stable readiness gate and must not be used to justify early token decisions. The cross-clock *free-run with one fixed W* could not be submitted because the protected runtime requires a head's training clock to match the job clock; four rejected preflight specs 67–70 remain `UNUSED_SPEC` with no model markers. We did not rewrite or bypass that contract. The no-refit teacher crossover answers the narrower causal question and shows a strong quality cost; no contract change is warranted for a policy already failing that gate.

## Provenance

- State output: `output/jobs/012`, `025`, `028`, `016`, `032`, `035`, `020`, `039` and captures `002`, `004`, `006`, `026`–`040`.
- Comparator audit: `output/audit_state_comparator.py` → `output/state_comparator_method_audit.json` shows representative eventful capture rows had six identical zero logits from selected `span`, while the fitted state-0 TRAIN heads had Frobenius norms 12.6513 and 11.2597.
- Corrected teacher rescore: `output/rescore_state_captures.py` → `output/corrected_state_capture_rescore.json`. Earlier `output/state_compare_seed202640*_0_vs_*.json` decision fields are superseded because they used the zeroed fixture projector; their physical and feature-distance fields are retained only as diagnostics.
- Chemistry extraction: `output/analyze_state_chemistry.py` → `output/state_chemistry_snapshots.json`.
- SLL-axis source audit: `output/audit_sll_axis_bypass.py` → `output/sll_axis_bypass_audit.json` (static, no Torch/model job).
- Dynamic state paths: `ziwago/core/synapse.py:176, 860-934`; `ziwago/cortex/column.py:627-630,843-847,1088-1092`; `ziwago/cortex/astrocyte.py:61-120`; `ziwago/organism/integrated.py:979,1280-1307`. V2 telemetry omits per-path `u_syn`, `stp_gain`, astrocyte Ca/theta, and 2-AG eject.
- Readiness analysis: `output/analyze_v2_state_readiness.py` → `output/state_readiness_offline.json`; `output/analyze_free_readiness.py` → `output/free_readiness_evidence.json`.
- Session status: `output/session.json`; 90 primary launches and 0 repair launches are complete. Specs 67–70 are registered but `UNUSED_SPEC` after a protected preflight rejected clock/head mismatch; no global model markers or model jobs exist for them. The 24-slot independent final reserve remains untouched.

## State × downstream-RNG crossover — controlled replication

A two-seed same-head comparison now controls the random stream *after* the 0/12-tick intervention. The branch receives deterministic per-sequence RNG fingerprints before native query preparation and again at the generation continuation. All altered physical states are retained. Across seed 20264014 and 20264015, the paired arms have identical query, native preparation, learned/structural weights, fitted W and post-state RNG fingerprints. Four of eight generated strings differ, so dynamic state can change the trajectory independently of downstream RNG-stream advancement. Yet both arms score 0/8 exact, 2/8 correct first tokens, and 8/8 fresh first events. The effect is on behavior, not a demonstrated improvement in language.

This strengthens the claim that runtime state is a causal input to generation, but the intervention still advances multiple coupled carriers. It does not identify a transmitter, synapse class, or readiness variable. It rejects a simple deterministic statement that “more state ticks restore speech.” Do not add a wait-duration/ATP/event-count gate.

The 0-tick seed-20264014 trace came from slot 241. The stock rescorer rejected its recorded per-sequence RNG seed against the job's base-seed metadata; the raw trace was preserved and independently checked with a strict derivative that alters only that one seed assertion. The derivative verifies the deterministic seed formula and equal before/after fingerprints. Standard rescore still records slot 241 as incomplete; do not overwrite that ledger status.

## Temporal prefix interpretation correction

The earlier diagnostic that appeared to show correct token evidence disappearing as dwell grew is not causal evidence of signal loss. The offline raster feature re-partitions each longer prefix into four *relative* bins, moving old physical events to different coordinates. The prefix-geometry audit demonstrates this for every length transition. Two append-stable alternative encodings failed to beat the existing full-span representation on grouped TRAIN CV and have insufficient per-seed class support. Keep the claim local to the lab feature probe; it does not establish how production SLL changes features.

## Decision for the next architecture step

The unresolved layer is now the mapping from fresh event patterns to useful decoder evidence. If a later session tests mechanisms, first record per-path `u_syn`, `stp_gain`, effective weights, astrocyte Ca/threshold, dendritic voltage/plateau, refractory/energy and volume eject at each tick. Then branch from an identical prepared snapshot and change one named carrier at a time with the same downstream RNG. Require improved held-out target rank/NLL *and* replicated free generation before making a readiness mechanism. Current observations do not support local ledger training or a production state intervention.
