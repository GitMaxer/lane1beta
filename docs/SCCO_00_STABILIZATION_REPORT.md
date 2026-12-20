# SCCO-00: architecture stabilization

**Date:** 2026-12-06 (follow-up to 2026-12-02)  
**Status:** SCCO-00 state-integrity fixes and the evaluation eligibility-trace follow-up are implemented; targeted acceptance checks pass. This is not a full-corpus training or generation-quality result.

## Scope held fixed

No changes were made to the organism concept, Mesh algorithm, chemistry model, output vocabulary, or local-learning rule. No additional language head or global backpropagation was introduced. The changes are about mutation boundaries, serializable state, exact resume points, and honest training provenance.

## P0: state safety

| Requirement | Implemented behavior | Evidence |
|---|---|---|
| Evaluation cannot alter durable synaptic weights, including homeostasis | `GenesisSynapse.homeostatic_scale()` returns `blocked_learning_disabled` before scaling any row when learning is disabled. `evaluation_context()` sets learning flags off, wraps existing mutator APIs, and restores dynamic state and RNG in `finally`. `u_syn` and `eligibility` are copied as evaluation-volatile state: if a tick transiently changes either, rollback restores it without classifying the change as a durable-weight violation. Other large aliased tensors remain version-guarded and disk-restored before a loud failure. | `test_homeostatic_scale_cannot_update_durable_weights_when_learning_is_disabled`; `test_evaluation_context_rolls_back_after_exception_and_blocks_homeostatic_weights`; `test_evaluation_context_restores_transient_synaptic_eligibility_without_false_alarm`; `test_evaluation_context_allows_integrated_cortical_tick_and_restores_traces`; `test_evaluation_context_reports_path_of_mutated_aliased_large_tensor` |
| Exception-safe rollback | A forced exception after dynamic chemistry, membrane, and synaptic-resource changes restores the runtime snapshot. Durable-weight mutation paths remain disabled during the context. | Same exception tests above |
| Independent beam/VTE branches | Lightweight beam snapshots now include `u_syn` and `eligibility`; chemistry, RNG, cortical state and SON branch overlays are restored from each parent. The VTE commit path explicitly restores the selected branch while preserving the VTE simulation counter. | `test_light_beam_snapshot_restores_u_syn_and_eligibility`; `test_beam_factor_two_is_independent_of_candidate_iteration_order`; `test_vte_commit_restores_selected_beam_state_without_overwriting_vte_count` |

Large learned matrices are still excluded from the per-branch clone to avoid the documented memory multiplier. The implementation therefore depends on the evaluation mutation barrier for those tensors; a version-counter guard fails loudly if an unguarded write is discovered. It does not silently claim to undo an unexpected write to an aliased large matrix. A production evaluation log dated 2026-12-06 showed transient `eligibility` updates being rolled back and then incorrectly reported as a failed evaluation; those traces are now explicitly cloned and restored. The same fresh-organism production probe was rerun after the fix and completed with `status=ok`; this verifies the evaluation/rollback path, not learned generation quality.

## P1: checkpoint and runtime-state fidelity

| Requirement | Implemented behavior | Evidence |
|---|---|---|
| New fields survive old/partial runtime snapshots | Default restore preserves constructor-created attributes absent from older snapshots. Attribute deletion happens only for explicit exact rollback (`remove_missing_attributes=True`) and transient `_last_*` cleanup. | `test_legacy_runtime_restore_preserves_constructor_fields_missing_from_checkpoint` |
| Shared Python object identity | Runtime-tree export/load now records object IDs and references, including cycles. | `test_runtime_roundtrip_preserves_shared_python_object_identity_and_cycles` |
| Overlapping `copy_()` sources and targets | Restore clones snapshot sources that alias another destination and avoids reusing distinct destination views into shared storage. | `test_runtime_restore_handles_cross_field_overlapping_sources`; `test_runtime_restore_clones_partially_overlapping_storage_before_copy`; `test_runtime_restore_does_not_preserve_unrecorded_target_aliases` |
| Continuation positional encoding | Beam position starts after the existing prefix, so a continuation does not re-enter positions zero onward. | `test_continuation_beam_uses_absolute_response_positions` |
| Selected branch dynamic state | VTE selection calls the explicit selected-branch commit helper. | `test_vte_commit_restores_selected_beam_state_without_overwriting_vte_count` |
| Conversation turn recording | Ordinary chat writes an `observed_conversation` record, separate from episodic conclusions and verified knowledge. Evaluation does not write it. | `test_assistant_grounding_verifier_does_not_rewrite_or_quarantine_response` |
| Corpus pair cursors | UltraChat and PersonaChat retain file/batch/row/pair offsets; PersonaMem and NPC retain line/pair offsets; existing OASST2 and Cornell in-record offsets remain. Compact cursor state is now an optional runtime-snapshot field. | `test_parquet_cursor_resumes_at_sibling_pair_in_same_row`; `test_jsonl_cursors_resume_inside_one_dialogue_record`; OASST2 and Cornell cursor tests; `test_streamer_cursors_roundtrip_and_legacy_snapshot_preserves_live_cursor` |
| Legacy `u_slow` migration | Matrix-to-row reset is restricted to the recognized Fusi–Zenke shield state with `magnitude_v1` semantics and its configuration schema. Unrelated tensors named `u_slow` are untouched. The migration records source/target layout and semantics and confirms weights were not changed. | `test_legacy_u_slow_migration_only_changes_metaplasticity_shield_state`; existing shield migration tests |
| Observed vs. partially/fully trained pairs | Wave telemetry reports a stable content-derived `pair_id`, requested modules, per-module local update counts, completed modules, and `observed` / `partially_trained` / `fully_trained`. `fully_trained` means every requested module reported at least one local update for that pair; it does not mean target mastery. The status is also written to the pair's provenance record. | `test_training_report_distinguishes_observed_partial_and_complete_pair_paths` |

The cortex and chemistry continue to share the integrated clock; restore migration seeds the cortex clock from chemistry where required. No clock algorithm changed in this slice. The single-clock/token-subtick and cortical-clock regression tests passed.

## Checkpoint compatibility

The runtime version remains `19`; `dialog_streamer_state` is additive and optional. A snapshot without it keeps the live streamer's current cursor. New cursor fields are validated as nonnegative integers. Partial old runtime snapshots preserve new constructor fields. A serialized tiny-core `torch.save` → `torch.load(weights_only=True)` → restore preserves the fingerprint of modified durable-weight tensors; shared-object and overlap round trips pass.

The large historical checkpoint `ziwago_v19_bankfixed_20261109.pt` was **not** loaded in this run. Compatibility with that full artifact is supported by the additive/optional schema and small runtime regressions, but remains unverified against the full file and its peak restore footprint. No weights were trained or promoted here.

## Test results

`py_compile` passed for the edited Python modules and tests.

Follow-up verification on 2026-12-06: the full beam/evaluation state test file
passed: **19 passed in 5.88 s**, peak 1.61 GiB. The production probe
`tools/probes/probe_evaluation_runtime_mutations.py --seed 20261206` completed
with `status=ok`, active experts `[9, 1]`, `spike_count=0`, and restored
`chemistry_tick=0`; peak process memory was 4.48 GiB under a 6.26 GiB Job
Object cap. The zero spike count is from a fresh untrained organism and is not
a generation-quality result. Logs: `runs/scco00_beam_eval_full_20261206.log`
and `runs/eval_production_probe_eligibility_20261206.log`. Focused rollback
logs are `runs/eval_eligibility_rollback_20261206.log` and
`runs/eval_integrated_tick_rollback_20261206.log`.

Targeted command ran through `tools/limited_run.py` with RAM cap 4.28 GiB and CPU cap 25%:

```text
122 passed, 1 deselected in 8.04s
peak process memory: 1.65 GiB
```

The deselected test is `test_mesh_ne_gain_uses_zone_prediction_error_and_runtime_ablation`; a broader run showed it asserts an older exact chemistry-reference dictionary and fails because current state includes `alpha2a_tonus`.

An initial broad legacy integration run also surfaced six unrelated v20 contract failures: old tests expect `_inference_cortical_step`, `_chemistry_policy_features`, a `full_dwell` trace field, the retired fast-path broadcast behavior, and a trained decoder vocabulary in a tiny fixture. These were not changed to force the old API expectations. The specific SCCO-00 restore, clock, corpus cursor, and exception-path tests were rerun and pass. The full repository suite was not run.

Pytest cache was disabled for the final run; no warnings were emitted.

## Changed files

- `ziwago/core/synapse.py` — evaluation guard for durable homeostatic scaling; `u_syn` and `eligibility` are isolated as transient evaluation state.
- `ziwago/cortex/moe_cortex.py` — safe branch snapshot fields, object identity and overlap-safe restore.
- `ziwago/organism/flat.py` — old-field preservation, positional continuation, selected branch commit, resumable/checkpointed corpus cursors, shield-scoped migration, and pair-status telemetry.
- `ziwago/cognition/language/parts/banks.py` — per-input-pair readout update attribution.
- `ziwago_assistant.py`, `ziwago/cognition/dialogue.py` — observed-turn log kept separate from verified episodes.
- `tests/test_scco00_streamer_cursors.py`, `tests/test_v22_checkpoint_memory.py`, `tests/test_v22_beam_state_isolation.py`, `tests/test_p0_homeostatic_plasticity.py`, `tests/test_p0_channel_harness.py` — regression coverage.
- `GreatMapping.md` — current state and SCCO-00 evidence pointer.

## Remaining work

1. Run the seven outdated legacy assertions through an explicit contract review: refresh their expectations or restore intended behavior where it is still part of v19/v20. They must not be silently treated as green.
2. Load an available historical checkpoint under `tools/limited_run.py` and compare the learned-weight fingerprint before/after save → load; record measured peak RAM for that exact file.
3. Keep the beam snapshot invariant under future state additions: new mutable runtime fields must be classified as branch-local, shared, or durable and receive a regression.
4. Do not interpret pair `fully_trained` as learning quality. Held-out behavior remains a later SCCO stage after state-integrity acceptance.
