# V6 decision checkpoint — 2026-12-11 10:01 UTC

**Overall status: INCONCLUSIVE.** V6-001 remains the only protected forward (slot 1/93; 14.57 s); no fit or generation has run. New offline audit of its raw trace establishes the exact firing boundary in this specific fresh fixture: production `neuron.py` hash in the trace matches the current source, `USNeuronPool` defaults `enable_elif_metabolic_gate=False`, the fixture constructs a new MoE without restore, and the trace says no checkpoint was loaded. Reconstructing `(v_s_pre_reset > theta_eff) & (refr_before <= 0)` yields **0 mismatches / 4,352 cell-ticks**. At subject position 0 all 768 available cells remain subthreshold for k=0–11; maximum available-cell margin progresses from -14.075 mV to -0.156 mV. No supra-threshold refractory-blocked cell occurs before the first event at k=12. This localizes that silence before threshold crossing in the fresh fixture, but does not explain weak initial drive, establish generality, or show language benefit.

Using the packaged `replay.py` on a reconstructed passive 19-tick window (2 prep + 17 response; 38 zone rows) gives a narrow candidate signal: `aligned` first diverges at k=11 for zone 1 cell 5. Native margin is -0.155846 mV; aligned input shifts threshold by +0.184446 mV, projecting a +0.028600 mV margin and one spike. `band1` shifts only +0.046111 mV, leaving -0.109734 mV and no spike. Other registered arms have no first divergence. Replay stops at the first changed emitted spike and does not simulate subsequent feedback. It is not a live intervention. Evidence and reusable scripts: [`aa_001_native_threshold_audit.json`](aa_001_native_threshold_audit.json), [`audit_v6_001_comparator.py`](audit_v6_001_comparator.py), [`aa_001_replay_projection.json`](aa_001_replay_projection.json), [`replay_v6_001_projection.py`](replay_v6_001_projection.py).

The latest light resource gate at 2026-12-11T10:01:14.489540Z remains closed only on the free-RAM floor: available RAM 5,059,276,800 B versus 5,500,000,000 B; calculated process cap 2,023,710,720 B passes; disk 20,224,430,080 B and CPU 21.2% pass. V6-002 did not reach full preflight and remains unreserved; no Torch was imported by the light check. No own Python/model process was left running; ambiguous desktop/VM/system processes were not terminated. Next: continue offline validation and run only the already registered V6-002 after both fixed RAM gates and full official preflight pass.

---

# V6 decision checkpoint — 2026-12-11 09:15 UTC

**Overall status: INCONCLUSIVE.** One protected, checkpoint-free, teacher-forced baseline forward completed as V6-001 (slot 1/93 used; 14.57 s; returncode 0). Four positions had fresh events and nonzero SLL features, with raw zonal spike counts matching the ledger (7, 22, 25, 14). The initialized 516×6 readout W was all zeros, making every logit zero and ID 13 (`.`) a tie winner. No trained-head quality or free generation was measured. `target_in_forward=false`; `learning_calls=0`; production and checkpoint were untouched. Independent details: [`AA_001_DIAGNOSTIC.md`](AA_001_DIAGNOSTIC.md), [`aa_001_rescore.json`](aa_001_rescore.json), raw trace [`jobs/001/trace.jsonl`](jobs/001/trace.jsonl), SHA-256 `14aab52f2ffedb9c147bf66b2046178d2eea10c8885195375c76888189c618f0`.

V6-002 (`v6_disabled`) preflight stopped before model initialization at 09:04:45Z; `torch_imported=false`, `model_started=false`, and no slot was consumed. Latest light gate at 2026-12-11T09:15:12.585277Z: available RAM 4,970,311,680 B; process cap 1,988,124,672 B; the RAM floor and 2.00 GB cap gate are not satisfied. No other user processes were terminated. The earlier 08:50 checkpoint below is retained as historical context and is superseded by this update.

---

## A/A-001 event-clock detail — 2026-12-11 09:20 UTC

The 17-tick SLL span retains the full physical window. The onset marker is not a spike: target subject position 0 first spikes and reaches Mesh winner/source at local k=12; action at k=1; punctuation and EOS at k=0. Across four positions the raster density is 0.64%, 2.02%, 2.30%, and 1.29%; the counts match Mesh evidence-ledger spike totals. These values are a single untrained sequence and cannot establish generalization or P benefit. At this 09:20 checkpoint the post-latch status had not yet been audited, so the cause of the early silence was still unresolved. The 09:47 source/fixture and comparator reconstruction above supersedes that provisional caveat for this fresh fixture only. Raw details are in [`AA_001_DIAGNOSTIC.md`](AA_001_DIAGNOSTIC.md).

---

# V6 decision checkpoint — 2026-12-11 08:50 UTC

**Overall status: INCONCLUSIVE.** No V6 model forward or generation has run. The latest official preflight (`preflights/preflight_20261211_013504.json`) stopped before Torch/model initialization at 4,748,324,864 bytes available and a 1,899,329,945-byte process cap. The newest lightweight reading (`resource_checks/light_20261211_085010.json`) is 4,823,367,680 bytes available, 676,632,320 bytes below the fixed 5,500,000,000-byte floor; its 1,929,347,072-byte cap is 70,652,928 bytes below the separate 2,000,000,000-byte minimum. Disk and CPU gates pass. The combined gate is therefore closed. The model slot count remains **0**.

## Current decisions by workstream

| Workstream | Status | Evidence / decision |
|---|---|---|
| H — paired training of the single SLL readout | **No promotion** | Historical V5 TRAIN-only diagnostic on three supported seeds: Native 3/36 joint, paired H 3/36, ridge 3/36. H reduced mean NLL slightly vs Native but ridge was better and H did not improve joint acquisition. This does not select H and is not V6 evidence. New V6 TRAIN captures have not run. |
| M — passive comparator capture | **Prepared; not run** | Package and production pins passed the last full preflight; current lab harness is 59/59, protected validate-only is 2/2, and the 8/8 no-Torch negative controls pass. The resource gate remains closed. No causal trace from V6 exists yet. |
| P — physiological threshold timing | **Not run** | Must follow M and replay on complete, valid V6 sidecars. Do not infer a physiological effect from the archived V5 readout analysis. |
| TDR / episodic retrieval | **Enabled but unpopulated in this disposable fixture** | The fixture had silently forced TDR off; that lab-only assignment is removed. Route requests TDR and checks it remains enabled. However, the fresh no-checkpoint fixture has an empty `col_to_tok` map and zero episodic records, so this run cannot establish trained-memory retrieval efficacy. No synthetic memory was injected. |
| Production and checkpoint | **Unchanged** | Only files under the isolated V6 lab/output tree were edited. Production `ziwago/core/neuron.py` remains at SHA-256 `5234c348e48d5ff4096910453e0f732bb2928867dee3b8811be79c9f847e199a`. No checkpoint loaded. |

The archived fourth seed `20264003` remains visible but is not part of the 36-query aggregate: only 2 fresh `You` targets occur across all prompts, both in family `train:1`; when that family is held out, token 921 is absent from fresh training support and all four heads are unsupported. See [`seed_20264003_support_audit.json`](seed_20264003_support_audit.json).

## Control caveat: cyclic Sham has true-pair collisions

The exact V6 cyclic-shift formula creates real response-pair constraints in the Sham arm because there are four whole-response codes but six families. Assuming all capture rows are fresh, 32/240 Sham edges (13.33%) in the full TRAIN fit and 16/160 (10%) in each five-family CV fit join examples with the same true response. The row-level audit is [`sham_collision_audit.json`](sham_collision_audit.json). These are design upper bounds; silent positions reduce actual support. Before selecting H, recompute from captured fresh rows and report both raw and common-support results. No H result has been selected.

## Validated infrastructure

- V6 package SHA pins: 17/17; production pins: 12/12.
- Current tests: **59/59** pass, zero failures/errors/skips; `py_compile` passes. Protected validate-only: **2/2**. Negative controls: **8/8**. Torch was not imported by these checks.
- Additional pinned-V5 audit: 0 top-score ties among 142 fresh positions per arm (tie tolerance `1e-9`); 9/9 family folds have disjoint sequence IDs and all readout fits are supported. Peak RAM 0.07 GB under `limited_run.py`; this is historical diagnostic only.
- Runner provenance fix: optional fitted W is installed before the branch baseline hash; trace carries initialized, post-load, source-file and matrix hashes. Every episode verifies no drift in all hashed `E/T/W/Z/R` groups. This contract remains covered by the current **59/59** suite.
- Comparator coverage semantics: an observed all-zero raster is distinct from a missing zone callback; `V6_COMPARATOR_AUDIT.md` records that only the latter is `sparse_ticks`, and neither case invents spikes.
- Protection-state reconciliation: PASS; no numeric reservation/job/spec slots, child start sentinel, Torch import, or model start.
- Latest official preflight: [`preflight_20261211_013504.json`](preflights/preflight_20261211_013504.json), `BLOCKED_RESOURCE`; `torch_imported=false`, `model_started=false`.
- Newest light-only resource check: [`light_20261211_085010.json`](resource_checks/light_20261211_085010.json), available RAM 4,823,367,680 bytes and cap 1,929,347,072 bytes; both independent minima fail. No Torch/model start. Earlier blocked preflights remain preserved, and no model slot was consumed.
- Source-derived memory inventory for the checkpoint-free 2×32 fixture counts 2,164,768 bytes (~2.06 MiB) across selected known dense arrays; this is not total RSS or a reason to bypass either resource gate. See [`V6_MODEL_MEMORY_BUDGET.md`](V6_MODEL_MEMORY_BUDGET.md).
- A separate protected no-Torch Python reconstruction of the fixture's duplicate tokenizer maps retained 54,380,769 Python-heap bytes (55,691,577 peak), with a 0.15 GB process peak. This rules out that specific object layer as a multi-GB explanation, but says nothing about Torch/native allocations; raw record `v6_tokenizer_object_memory.json`.

### Resource-history reconciliation — 2026-12-11 05:26 UTC

All 19 light snapshots through 08:50 UTC were independently normalized against the fixed gate in `v6_resource_history_20261211_0850.json`. None was eligible. Maximum available RAM remains **5,250,367,488 bytes** at 02:35:51 UTC, still **249,632,512 bytes below** the 5.50 GB floor; its cap passed at 2,100,146,995 bytes. The 08:50 snapshot fell by 81,711,104 bytes since 08:20 and remains 426,999,808 bytes below the peak. Disk remains 18,709,200,896 bytes. Every saved cap formula and the no-Torch/no-model/zero-slot indicators reconciled. Earlier resource-history normalizations remain preserved.

## Next highest-information action

Wait for resources to become available, then run a light resource check and the complete V6 preflight. Proceed only when the V6 thresholds pass (available RAM ≥5.50 GB and process cap ≥2.00 GB). The first protected work should be the prescribed A/A check and passive TRAIN M capture on the registered seeds. Then run replay against the actual sidecars. Admit P only if the pre-registered replay-eligibility and cross-seed reachability criteria pass. Before using H, compute its actual Sham collision and event-support rates and perform the planned common-support comparison. Keep H and P separate; do not combine them in this iteration.

If the resource gate remains closed, spend remaining time on offline provenance and harness review only. A blocked model run is not evidence that the biological or learning hypothesis failed. The fit/decision consumer path now has a separate Torch-free raw-trace normalizer, documented in [`V6_POSTPROCESS_AUDIT.md`](V6_POSTPROCESS_AUDIT.md); it is synthetically verified but has not yet processed a real terminal model trace.
## Update — 2026-12-11 01:37 UTC

The newest official preflight, `preflights/preflight_20261211_013504.json`, remains `BLOCKED_RESOURCE`: 4,748,324,864 bytes available, 1,899,329,945-byte process cap, CPU 17.4%, and 20,697,976,832 bytes disk free. The gate requires at least 5,500,000,000 bytes available and a 2,000,000,000-byte cap. No model or Torch start occurred; no reservations or job directories exist.

The lab launcher was hardened before spending any slot. Protected-child validation now uses a unique temporary spec; a failed check leaves only an auditable validation record, not a numbered spec that blocks future slot allocation. Timeout partial output is retained. The complete package/runtime harness passes **35/35**, with zero failures, errors, or skips; `py_compile=PASS`, `torch_imported=false`. This is harness validation only, not a model result.
## Update — 2026-12-11 01:47 UTC: historical feature and projector separation

A new reproducible audit over the saved V5 TRAIN captures separates the actual initial SLL projector from the offline refit called `Native` in earlier CV summaries. The capture protocol set initial `W` to exactly zero in all three seeds (516×6; zero fraction 1; mean stored span-logit norm 0). Recomputing `X @ W` matches the trace with max absolute error 0. This is expected for a feature-capture job, so the frozen-zero-W scores are not an organism baseline.

A TRAIN-only leave-one-family-out ridge refit reproduces 14/36 first-token hits (14/34 fresh), 10/36 verbs, and 3/36 joint first+verb. Yet the 516-D features themselves differ in 17/18 common-fresh subject pairs and 18/18 common-fresh verb pairs (nonzero ΔX throughout), with median L2 norms 0.4866–0.8963 for subject and 0.5637–0.7014 for verb contrasts across seeds. The fitted direction transfers inconsistently: positive oriented margin in 10/17 subject and 9/18 verb contrasts. Evidence is teacher-forced, historical, and small-corpus; it suggests readout generalization, not absent raw distinctions, as the better follow-up question. It does not answer V6.

Reproduction script and full raw per-pair results are `audit_v5_representation_transfer.py` and `v5_representation_transfer_v3.json`. Output SHA-256: `66a2a404d5df357949dd59a51ac79da97c814b79c24c181497e312b8e1051431`; peak RAM 0.81 GB under the 2.22 GB limiter cap; Torch not imported.
The expanded V5 geometry audit further finds near-zero cross-family alignment of subject and verb main-effect vectors (seed means shown in `V5_REPRESENTATION_TRANSFER.md`), while supported within-family subject×verb interactions exceed the mean verb-effect norm by 1.36–2.28×. This supports a provisional engineering concern that context/family-specific feature geometry contributes to the OOF readout instability. It is not a causal demonstration and does not replace V6 M/H/P.


## Update — 2026-12-11 02:09 UTC: current resource gate and harness status

The latest lightweight resource check is [`light_20261211_020927.json`](resource_checks/light_20261211_020927.json): available RAM **5,135,081,472 bytes (4.78 GiB)**; the official V6 process-cap calculation (`floor(0.40 × available)`) is **2,054,032,588 bytes (1.91 GiB)**; free disk is **20,782,735,360 bytes** and one-second total CPU is **1.5%**. The calculated cap clears the 2,000,000,000-byte minimum, but the independent available-RAM requirement of 5,500,000,000 bytes is still short, so this is not authorization for a model launch. No official full preflight was repeated, no reservation/job was created, `torch_imported=false`, `model_started=false`, and model slots used remain **0**.

The current lab harness record remains **38/38 PASS, 0 failures/errors/skips**, and the latest protected validate-only boundary passed without launching a child or importing Torch. These checks establish harness readiness only; they do not supply a V6 forward, capture, or generation result.


## Update — 2026-12-11 02:13 UTC: sham control lower bound

A standalone, model-free combinatorial audit [`sham_collision_lower_bound_audit.json`](sham_collision_lower_bound_audit.json) establishes that the prescribed cyclic Sham reaches the **minimum attainable** true-pair collision count under this design: each response code is assigned to only four Sham buckets while there are six families. The balanced pigeonhole lower bound is 32/240 cross-family edges (13.33%) in the full TRAIN fit and 16/160 (10%) in each five-family leave-one-family-out fold; the specified offsets match that bound in all seven fits. Thus Sham is not a pure label-independent null, but the contamination is not an avoidable implementation mistake within the fixed four-bucket/six-family design. Keep the protocol unchanged and report actual collisions on fresh support if captures become available. Reproduce with `audit_v6_sham_collision_lower_bound.py` under `tools/limited_run.py`; no model/Torch was used.

The latest resource reading remains below the independent available-RAM gate: 5,135,081,472 bytes available versus 5,500,000,000 required. The cap clears its own minimum, but the combined gate remains closed. The current harness is 38/38 with no failures/errors/skips; the protected validate-only boundary passes. Model slots used: 0.


## Update — 2026-12-11 02:19 UTC: archived event-to-source latency is not a quality proxy

A rowwise join of the pinned V5 `event_stage_audit`, `threshold_gate_audit` and supported OOF errors is saved in [`V5_EVENT_LATENCY_RECONCILIATION.md`](V5_EVENT_LATENCY_RECONCILIATION.md), with raw rows in [`v5_event_latency_reconciliation.json`](v5_event_latency_reconciliation.json). On 36 first positions from the three supported seeds, 34 were fresh and 2 silent. For all 34 fresh rows, the first comparator crossing, emitted zonal spike, first zone-raster event and first Mesh source aligned at the same tick; comparator/emitted/raster event counts also matched rowwise, with zero refractory- or metabolism-blocked comparator events. Among the 34 fresh rows, the only source before k=8 was wrong under archived OOF readout; correct median source onset was k=11.5 versus k=10 for wrong rows. The sample is small and historical, so this does not prove that earlier timing harms quality. It does mean latency alone does not justify P; only the V6 pre-registered replay and quality path can do that.

Resource state: the last light check recorded 5,135,081,472 bytes available and 2,054,032,588-byte calculated cap. The cap clears its gate; RAM remains 364,918,528 bytes short of the 5,500,000,000-byte requirement. No full preflight or model job was repeated; slot count is 0. Harness remains 38/38 with no failures, errors or skips; the latest validate-only probe passed before Torch and child start.


## Update — 2026-12-11 02:22 UTC: class and wording-family confounds

The descriptive V5 table [`V5_EVENT_LATENCY_STRATA.md`](V5_EVENT_LATENCY_STRATA.md) shows balanced first-token outcome rates for both subject classes: **7/17 each**. By wording family, results are **5/10, 6/12, and 3/12**, while median first-source onset is **k=11, 11, and 10**. The weakest family is not slower; this points toward family-dependent feature/readout geometry as a historical issue and provides no quality-based justification for an early-threshold P change. This remains a small, teacher-forced V5 analysis.

Light resource check [`light_20261211_022156.json`](resource_checks/light_20261211_022156.json) at 2026-12-11T02:21:56.255683Z: available RAM **5,246,291,968 bytes**, which is **253,708,032 bytes below** the 5,500,000,000-byte gate; cap **2,098,516,787 bytes** clears 2,000,000,000; disk **20,780,343,296 bytes**. The gate remains closed; no full preflight/model/Torch was started. Harness is **38/38**, zero failures/errors/skips; validate-only remains PASS.


## Update — 2026-12-11 02:26 UTC: complete archived V5 event bridge

[`V5_EVENT_BRIDGE_ALL_SEEDS.md`](V5_EVENT_BRIDGE_ALL_SEEDS.md) includes the unsupported fourth seed as event-only rather than dropping it. Across all four archived seeds, preparation produced no events on **96/96 ticks**; first response windows were fresh on **41/48** prompts and silent on 7; only one source occurred before k=8. Seed 20264003 is 7/12 fresh and has no quality score because its OOF class support fails. On the three supported seeds, comparator, emitted spike, raster and Mesh source reconcile rowwise; no output event was blocked by refractory or metabolic gates in those active first windows. This leaves an upstream/pre-event question for silent windows and a readout/family-transfer question for active errors. It remains historical V5 teacher-forced data, not V6 biology or free generation.

Current light gate at 2026-12-11T02:26:08.939545Z: available RAM **5,248,921,600 bytes**, cap **2,099,568,640 bytes**, disk free **20,777,627,648 bytes**, CPU **3.8%**; status **BLOCKED_RESOURCE_LIGHT_CHECK**. No model slot or Torch was used.


## Update — 2026-12-11 02:31 UTC: temporal-phase attribution and V5 input provenance

The readout-margin decomposition is in [`V5_OOF_PHASE_MARGIN_ATTRIBUTION.md`](V5_OOF_PHASE_MARGIN_ATTRIBUTION.md). For first-token decisions, temporal phase 3 contributes **79.5%** of pooled absolute margin on correct rows and **73.7%** on wrong rows; phase 2 contributes most of the remainder. For verb decisions, the four temporal phases contribute roughly **24–27% each** on both correct and wrong rows. The four scalar summaries together contribute <0.05%. Since this is absolute attribution, it does not identify whether a feature pushes toward or away from the target; phase labels also do not map to exact physical-tick ranges without the producer contract. It suggests that late-phase feature dominance alone is not sufficient for a correct subject readout.

The ten V5 files used in event/data audits match byte-for-byte between the working V5 output and the V5 evidence ZIP embedded in the V6 package ([`v5_archive_provenance.json`](v5_archive_provenance.json)); ZIP SHA-256 `92bdaea1e1393d1079d82a7f6afa4aad3392203308261cb7a1641cfbcec877b5`.

Light resources at 2026-12-11T02:31:29.980222Z: available RAM **5,244,444,672 bytes**, cap **2,097,777,868 bytes**, CPU 1.2%; gate **BLOCKED_RESOURCE_LIGHT_CHECK**. No V6 model/Torch start or slot.


## Update — 2026-12-11 02:35 UTC: directive provenance and current gate

The downloaded V6 directive SHA-256 `2f4227405a8c8972a4919d234a1e7d763e986d6ecea8994fcf57ab3203755621` exactly matches packaged `START_HERE.md`. The separate `Ziwago_V6_Math.md` attachment is absent at the checked Downloads/workspace/attachment paths and absent from the V6 package SHA manifest. The documented equations in packaged `ENGINEERING.md` and `START_HERE.md` remain available and are the basis for this iteration; the missing standalone file is recorded as a deliverable deviation in [`v6_external_document_provenance.json`](v6_external_document_provenance.json).

Offline evidence is consolidated in [`OFFLINE_RESEARCH_SYNTHESIS.md`](OFFLINE_RESEARCH_SYNTHESIS.md). V5 raw-input provenance is byte-identical for 10/10 checked files, and phase-attribution is explicitly absolute/noncausal. No additional H/P selection is warranted without V6 sidecars.

Current light resource snapshot 2026-12-11T02:35:51.305753Z: available RAM **5,250,367,488 bytes** (short by **249,632,512 bytes**), cap **2,100,146,995 bytes**, disk free **20,771,549,184 bytes**, CPU 1.2%; gate **BLOCKED_RESOURCE_LIGHT_CHECK**. Harness **38/38 PASS**, zero failures/errors/skips; latest protected validate-only remains PASS. Model slots used: **0**.

## Update — 2026-12-11 02:53 UTC: offline H sensitivity; model gate still closed

Two additional historical V5 diagnostics are complete. The exact family-deletion table and paired-prediction transitions are in [`V5_FAMILY_INFLUENCE.md`](V5_FAMILY_INFLUENCE.md); signed coordinate decompositions for one subject error and one action error are in [`V5_SELECTED_ERROR_COORDINATES.md`](V5_SELECTED_ERROR_COORDINATES.md). Both analyses are TRAIN-only and operate on saved captures; neither constructs an organism or imports Torch.

The paired auxiliary objective materially moves the fitted probe (`median ‖ΔW‖/‖W‖=0.1236`, median cosine `0.99292`) but does not improve the archived joint metric over ridge: both are **3/34** on prompts fresh at both positions. Paired-vs-ridge has no first-token flips, one action win and no losses; its mean four-position teacher NLL is **0.002881 nat worse**. In the leave-one-held-out-family aggregates, joint accuracy never exceeds ridge. This makes the V5 result more specific: the effect is not “the penalty did nothing to W,” but the change did not yield demonstrated compositional transfer. It is still too small and old to determine V6 H; do not select or reject V6 H from this evidence.

The exact signed feature attribution shows why absolute phase mass is insufficient: for `You` vs `They`, target-minus-rival margin is `−1.749446`, split `−0.803590` across its top 12 coordinates and `−0.945856` across the remainder. For `walk` vs `run`, margin is `−0.778585`, with top-12 sum `−0.231628` and remainder `−0.546957`. This is a linear probe decomposition, not neuron-level causality or the production-trained SLL W.

Correct light `psutil` snapshot 2026-12-11T02:53:31Z: RAM available **5,213,908,992 bytes**, process cap **2,085,563,596 bytes**, disk **20,752,883,712 bytes**, CPU 1.2%. RAM is **286,091,008 bytes below** the independent 5.50 GB threshold; cap, disk and CPU gates pass. No full preflight, model job, Torch import, reservation or slot use. Two intermediate failures in the new offline audit code (missing serialized `status`, then treating nonfresh NLL as a number) are retained as logs; corrected scripts completed and reconciled against the prior audit.

The next step remains the V6 light resource check after a meaningful interval. Only if both RAM and cap thresholds pass should the official preflight and prescribed A/A→M sequence begin. Until then status remains **INCONCLUSIVE_RESOURCE_BLOCKED**, not biological failure.

## Update — 2026-12-11 03:00 UTC: exception cleanup in the disposable route

Static review found a harness lifecycle defect: if `prepare_query` raised after creating the sidecar but before the first response-window cleanup, the route object retained `_v6_episode` and its row list. A later call on that same route could then observe stale capture state. The previous regression only checked that an assignment existed somewhere in the file; it did not establish cleanup on the `finally` path.

The V6 lab adapter now clears episode references before starting each call and in the transaction `finally`. The A/A exception probe now checks both `rt._v6_episode is None` and empty retained row references. A new source-contract regression checks the entry and exception cleanup sites. Harness result: **39/39 PASS**, zero failures/errors/skips; compilation includes runner, route and comparator; `torch_imported=false`. The protected validate-only probe passed both cases after the route source hash was updated; it created no model output or `child_started.json`, and the confirm-without-lock case still rejects before model initialization. Current pinned route SHA-256 is `5afdd437fbf2599d2362b6266112d5943cfac0ada02b52922c3cbe26d356889d`; runner SHA-256 is `004a9b34066cc6fc3c1e7824ab3c5d7bb04f83839b6cda33da7920bfaac2c3d7`.

This is a laboratory-runner repair only. No production code, weights or checkpoint changed. The actual model exception probe is still pending and must run only as part of an eligible protected A/A job after the RAM gate passes. The 02:53 light resource check remains the latest authoritative reading: **5,213,908,992 bytes available**, cap **2,085,563,596 bytes**, so the model gate remains **BLOCKED_RESOURCE**. Model slots used remain **0**.

One further archived-probe detail: paired H moves the two subject output columns (IDs 921/1119) by median **15.01%/14.64%** of their ridge column norms, versus **9.55%/10.44%** for the verb columns (1057/2513). This is consistent with the isolated first-position hit increase over λ=.001 but no joint improvement over ridge. See [`V5_PAIR_FIT_STRENGTH.md`](V5_PAIR_FIT_STRENGTH.md); this remains noncausal historical readout evidence and does not alter the V6 H decision.

## Update — 2026-12-11 03:15 UTC: negative-path checks and square contrasts

Two model-free historical/contract checks are now recorded. The V5 2×2 square summary ([`V5_SQUARE_PROJECTION.md`](V5_SQUARE_PROJECTION.md), raw [`v5_square_projection_summary.json`](v5_square_projection_summary.json)) finds nonzero feature differences in **17/17 common-fresh subject pairs** and **18/18 action pairs**, while the TRAIN-only leave-one-family-out probe moves the oriented margin the expected way in only **10/17** and **9/18**, respectively. This is a historical readout diagnostic only; the captured SLL W was zero and the projection is an offline refit, so this cannot establish V6 production causality.

The new pre-Torch negative-control audit ([`v6_negative_control_audit.json`](v6_negative_control_audit.json), runner [`audit_v6_negative_controls.py`](audit_v6_negative_controls.py)) passed **8/8** cases: seven deliberate corruptions were rejected (skipped physical tick, duplicate zone, nonfinite preparation signal, NaN spike output, changed TRAIN-plan hash, unregistered seed, truncated final JSONL record); an injected exception cleared the comparator ContextVar. It imported no Torch, started no model, and reserved no slot. The live organism rollback probe remains unrun. Two intermediate failures in this new *audit script* were fixture defects (a pool identity and then a missing seed in the synthetic JSONL contract); they are preserved in separate limited-run logs and are not biological/model outcomes. The initial limiter-log path was also absent, so that invocation stopped before starting its child; the directory was created and the corrected command ran under the same cap.

Light resource snapshot [`light_20261211_031436.json`](resource_checks/light_20261211_031436.json), at **03:14:36Z**: available RAM **5,209,141,248 bytes**, **290,858,752 bytes below** the V6 5.50 GB gate; process cap **2,083,656,499 bytes**, disk **20,745,056,256 bytes**, CPU **1.3%**. The combined gate remains closed; no full preflight or model slot was used. Continue offline work and retry only a lightweight resource reading after a meaningful interval.

## Update — 2026-12-11 03:27 UTC: conditioning is not the V5 H bottleneck

A TRAIN-only singular-spectrum check on the three archived V5 seeds and their three leave-one-family-out folds (`V5_PROJECTION_CONDITIONING.md`, raw `v5_projection_conditioning.json`) found 30–32 effective dimensions from the 516 feature coordinates. Ridge and paired-augmented designs have the same rank in every fold. The paired objective appends 14–16 difference rows, but those rows remain in the span of the observed training examples, as they must for pairwise differences. It modestly improves the median nonzero-spectrum condition number (29.23 → 26.55) while the median full ridge-regularized Gram condition changes slightly worse (159.1 → 163.8). Thus the historical lack of joint gain is not explained by a large nonzero singular-spectrum pathology; paired H reweights existing directions and changes W, but does not expand feature capacity. This is a bounded V5 result and neither selects nor rejects V6 H.

The first invocation of the offline audit pointed to an outdated V2 output path and stopped before reading data; the corrected run used the actual `output/jobs/` layout and completed under the 13% RAM / 30% CPU limiter (peak **0.58 GB**). No Torch, model, reservation, or slot was used. Current V6 model gate remains blocked pending the separate RAM threshold; keep the A/A→M protocol unchanged.

Light resource snapshot 2026-12-11T03:27:52Z: available RAM **5,162,074,112 bytes**, short of the independent gate by **337,925,888 bytes**; calculated process cap **2,064,829,644 bytes**, disk **20,754,382,848 bytes**, CPU **1.1%**. The combined gate is still closed, with **0/93** model slots used. No Torch import, full preflight, or model start occurred.

## State-hypothesis scope

This iteration's registered V6 jobs cannot test the main physiological-state hypothesis: the native protocol fixes `state_ticks=0`, `run_v6.py` hardcodes `Route(..., state_ticks=0)`, and `launch_v6.py` exposes no state-axis parameter. The reusable V2 helper's 0/4/12 interface is not a registered V6 experiment. There is also a concrete extension hazard: V6 opens the comparator Episode before query preparation and maps the first two ticks as `k=-2,-1`; inserting state-maintenance ticks while that Episode stays active would relabel/consume the intended first-response window. I recorded this boundary and the required safe protocol shape in [`V6_STATE_AXIS_SCOPE.md`](V6_STATE_AXIS_SCOPE.md). No state-axis code or organism behavior was changed. Thus the session cannot claim a causal answer about state unless the current pre-registered plan itself supplies it; it does not.

## Registered mechanism scope

Several V2 helpers are available to the disposable route but are deliberately dormant in the current V6 job: `run_v6.py` fixes `modes=["span"]`, passes no `memory_modes`, and sets `Clock(1,17,True,0)`. So this V6 iteration does not test raster/event/hybrid readouts, structured spike/proposal memory, or adaptive evidence diversity. The route imports for those modules do not count as use. Free generation exists but requires a TRAIN-fitted head; none is available until V6 captures and H fit complete. The exact present/registered/untested distinction is in [`V6_SCOPE_MATRIX.md`](V6_SCOPE_MATRIX.md). No additional mechanisms were enabled, preserving the fixed causal comparison.

## Update — 2026-12-11 04:01 UTC: protected launcher and comparator audit

The V6 lab's process-context guard originally required `limited_run.py` to be the immediate parent. A real Windows process trace showed a same-command Python trampoline between that parent and the limiter. I corrected the guard to search up to eight ancestors for the limiter with exactly the fixed 13% RAM / 30% CPU arguments, while retaining the independent `IsProcessInJob` requirement for the actual model process. The first repaired run passed 40/40; a follow-up spawn-error regression brought the suite to 41/41, still passing at 04:01:25Z.

The outer 1500-second model-job watchdog now records terminal timeout evidence and partial output; process-creation exceptions also receive terminal ledger records. Both outcomes mark the reservation consumed and forbid retries. Details and hashes are in [`V6_LAUNCHER_RELIABILITY.md`](V6_LAUNCHER_RELIABILITY.md). The suite has **41/41** formal package/adapter checks, and the protected validate-only lifecycle checks pass **2/2**; no model, Torch import, or slot has been used.

The model gate is still **BLOCKED_RESOURCE_LIGHT_CHECK**. At 03:43:38Z available RAM was **5,072,949,248 bytes**, below the fixed 5,500,000,000-byte floor; calculated process cap was **2,029,179,699 bytes**, disk free **20,755,619,840 bytes**, CPU **2.3%**. The next step is a later light-only check; full preflight and the registered A/A→M sequence start only after the combined gate passes.

The immutable TRAIN design itself passes a fresh no-Torch support audit: 24 examples, six balanced families, all four subject/action combinations in every family, four target sequences repeated across all six families, and all six target token IDs represented at their intended positions. The detailed counts and evaluation-prompt hashes are in [`v6_train_design_audit.json`](v6_train_design_audit.json). This removes corpus target support as a confound; neural-event availability and useful output remain unmeasured until a protected forward can run.

The comparator intervention and its time mapping were also statically traced through the pinned `USNeuronPool.step`; the diff changes only the test threshold used at comparison, retains the native effective threshold for adaptation, and checks the actual post-latch emitted raster. See [`V6_COMPARATOR_AUDIT.md`](V6_COMPARATOR_AUDIT.md). This remains measurement-boundary validation only, not a causal model result.

## Update — 2026-12-11 04:15 UTC: light resource gate remains closed

The V6 light-only checker measured 5,021,855,744 bytes available RAM (478,144,256 below the fixed 5,500,000,000-byte floor), a 2,008,742,297-byte process cap, 20,503,232,512 bytes free disk and 1.0% CPU. `torch_imported=false`, `model_started=false`, `model_slots_used=0`. The cap, disk and CPU thresholds pass; the independent available-RAM threshold does not. No full preflight or model run was attempted. Raw result: [`light_20261211_041511.json`](resource_checks/light_20261211_041511.json).


## Resource update — 2026-12-11 09:31 UTC

At the 09:30 checkpoint, light gate `resource_checks/light_20261211_093014.json` showed available RAM 4,499,746,816 B, cap 1,799,898,726 B, disk 18,599,907,328 B, CPU 14.8%. The fixed 5.50 GB available-RAM and 2.00 GB cap thresholds failed; no full preflight/model launch followed. This was superseded by the 10:01 check, with the cap now passing but available RAM still 440,723,200 B below its fixed floor. V6-001 is the only consumed slot; the preflight failure for V6-002 consumed none. No process from this research remains running.
