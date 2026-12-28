"""Wave52 follow-up: read-first native cortical teaching on one learned anchor.

An explicit laboratory protocol, not the normal training path. Query before
the teacher reward with hippocampal plasticity off; same real cortical tick
and prediction-credit route, once per pinned onset. Both teacher arms start
from the exact same already acquired weights and physiology; no forced DHT
receipt, query phase, synthetic memory or protected target.
"""
from tools.probes.causal_context_atlas import _require
from ziwago.organism.token_balance import token_training_scope
from ziwago.cognition.language.episodic_credit import credit_control


class _RollbackRehearsal(Exception):
    pass


def qualify_rehearsal(core, pairs, keys, *, check_time, max_ticks, recovery_extra_windows):
    from ziwago.organism.flat import _checkpoint_restore_transaction
    from ziwago.organism.trainer_handoff import data_sha256, _quiescent
    from ziwago.organism.native_slot_bundle import export_native_bundle, _inventory

    trained = export_native_bundle(core)["export_sha256"]
    initial_weights = data_sha256(_inventory(core)[0])
    rows = {}
    total_ticks = 0
    for pair, key in zip(pairs, keys, strict=True):
        paired = {}
        for enabled in (False, True):
            check_time()
            clock = int(core.chemistry.tick)
            start_replay = core.life.replay_events
            # This nested transaction restores the already learned before-image,
            # not the original untrained anchor of the enclosing factorial.
            try:
                with _checkpoint_restore_transaction(core):
                    with token_training_scope(core, max_ticks=max_ticks, balance=False,
                                              episodic_contrast=enabled) as scope:
                        old_training = core.life.training_active
                        core.life.training_active = True
                        try:
                            # No answer token enters prep. Close hippocampal
                            # plasticity; delay the native teacher reward.
                            prompt = core.decode_tokens(pair.stimulus_ids).strip()
                            raw = core.compute_stimulus_vec64(pair.stimulus_ids)
                            q, poles, _ = core._prepare_language_query(
                                prompt, raw, fast=True,
                                hippocampal_learning_override=False,
                                query_preparation_mode="role_address_theta")
                            q = core._decoder_query(q, poles)
                            votes, status = core._episodic_language_votes(q, [])
                            diagnostics = core._last_pool_c_meta["retrieval_diagnostics"]
                            prep_ticks = scope.executed_ticks
                            target = pair.response_ids[0]
                            contrast = credit_control(target, core.eos_token_id, votes,
                                                      diagnostics, enabled=enabled)
                            # Actual native reward and normal timestamped mesh
                            # prediction, without hippocampal writing/storage.
                            rpe = core.life.training_reward(core, pair.quality_reward_hint)
                            components, out, _, ids = core._language_token_components(
                                q, [], 0, cortical_learning=True, hippocampal_learning=False,
                                episodic_votes=votes,
                                mesh_recovery_extra_windows=recovery_extra_windows)
                            scores = components["spiking"]
                            before_score = data_sha256(scores)
                            before_input = data_sha256(out.presented_input)
                            gain = core._language_learning_gain()
                            update = core.spiking_language_loop.learn(
                                out, target, ids, task_modulation=gain, modulators=core.modulator_bundle(),
                                **({"contrastive_fraction": contrast["requested_fraction"]}
                                   if contrast["requested_fraction"] > 0 else {}))
                            _, receipt = core._language_credit_receipt(
                                core._training_pair_id(pair), [], target, q, out, update,
                                address=getattr(pair, "event_address", None), episode_end=False)
                            native = update.get("wave52_contrastive_credit")
                            if contrast["requested_fraction"] > 0 and receipt["loss_status"] == "scored":
                                _require(native is not None, "Missing native rehearsal contrast receipt")
                            if native and native["applied_fraction"] > 0:
                                _require(native["foil_token_id"] == receipt["predicted_before_update"]
                                         and native["target_credit_before"] == native["target_credit_after"]
                                         and abs(native["negative_mass_before"]-
                                                 native["negative_mass_after"]) <= 1e-5,
                                         "Invalid rehearsal native error conservation")
                            query, = scope.query_rows
                            result = {"credit_enabled": enabled, "query": query,
                                "query_ticks": prep_ticks, "ticks": scope.executed_ticks,
                                "direct_status": status, "contrast": contrast, "native_credit": native,
                                "teacher_receipt": receipt, "gain": gain, "rpe": rpe,
                                "score_sha256": before_score, "input_sha256": before_input,
                                "initial_weights_sha256": initial_weights,
                                "final_weights_sha256": data_sha256(_inventory(core)[0]),
                                "projector_delta_norm": update.get("readout_applied_delta_norm"),
                                "mesh_update_norm": update.get("mesh_update_norm"),
                                "event_credit_ticks": update.get("mesh_credit_event_ticks")}
                        finally:
                            core.life.training_active = old_training
                    _quiescent(core)
                    _require(int(core.chemistry.tick)-clock == result["ticks"]
                             and core.chemistry.is_awake and core.life.replay_events == start_replay,
                             "Rehearsal left native matched regime")
                    total_ticks += result["ticks"]
                    paired["contrast" if enabled else "native"] = result
                    raise _RollbackRehearsal()
            except _RollbackRehearsal:
                pass
            finally:
                _require(export_native_bundle(core)["export_sha256"] == trained,
                         "Rehearsal exact learned anchor restoration failed")
        a,b = paired["native"],paired["contrast"]
        _require(a["score_sha256"] == b["score_sha256"] and a["input_sha256"] == b["input_sha256"]
                 and a["ticks"] == b["ticks"] and a["gain"] == b["gain"]
                 and a["teacher_receipt"]["loss"] == b["teacher_receipt"]["loss"]
                 and a["teacher_receipt"]["target_token_id"] == b["teacher_receipt"]["target_token_id"],
                 "Rehearsal changed the native pre-update prediction")
        rows[key] = paired
    return {"protocol":"read_first_single_onset_no_hippocampal_writes",
            "source_restored":True, "initial_learned_sha256":trained,
            "total_physical_ticks":total_ticks, "pairs":rows}
