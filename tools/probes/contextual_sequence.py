"""Wave54: matched read-first sequence credit and physical AHP feedback.

Only the teacher receives the next target after the native prediction. The
onset-credit control presents exactly the same past teacher prefixes and
plastic local cortical windows, but does not issue SLL credit after onset.
No protected answer enters the teacher, or any reference enters generation.
"""
from collections import Counter
from contextlib import nullcontext
import math

from tools.probes.causal_context_atlas import _require
from tools.probes.read_first_consolidation import (
    _branch, _retention_wait, native_onset_lesson, retention_delta)
from ziwago.organism.token_balance import token_training_scope
from ziwago.organism.recall_probe import physical_receipt

ARMS = {"onset_native": (False, "observe"), "sequence_native": (True, "observe"),
        "onset_feedback": (False, "ahp_feedback"), "sequence_feedback": (True, "ahp_feedback"),
        "onset_calcium": (False, "calcium_feedback"), "sequence_calcium": (True, "calcium_feedback")}


def continuation_evidence(row):
    """After prompt-only generation, measure committed prefix, not teacher accuracy."""
    ids, decisions = row.get("surface_ids"), row.get("decoder_ids")
    options = row["expected_ids"]
    diagnostic = row.get("diagnostic", {})
    if (not isinstance(ids, list) or not isinstance(decisions, list) or not decisions
            or not diagnostic.get("main_beam_entered") or diagnostic.get("generation_route") != "beam_decoder"):
        return {"available": False, "prefix_length": None, "full_surface": None,
                "committed_eos": False, "adjacent_repeats": None}
    def prefix_length(option):
        count = 0
        for actual, expected in zip(ids, option):
            if actual != expected:
                break
            count += 1
        return count
    return {"available": True, "prefix_length": max(prefix_length(o) for o in options),
            "full_surface": any(tuple(ids) == tuple(o) for o in options),
            "committed_eos": diagnostic.get("committed_native_eos") is True,
            "adjacent_repeats": sum(a == b for a,b in zip(ids, ids[1:]))}


def sequence_summary(lessons, eos):
    kinds = {k: Counter() for k in ("onset", "continuation", "eos")}
    for lesson in lessons:
        for pos, (target, row) in enumerate(zip(lesson["targets"], lesson["positions"], strict=True)):
            kind = "eos" if target == eos else "onset" if pos == 0 else "continuation"
            c = kinds[kind]
            c["presented"] += 1
            receipt = row["receipt"]
            _require(receipt["target_position"] == pos and receipt["target_token_id"] == target
                     and receipt["prefix_ids"] == lesson["targets"][:pos], "Misaddressed sequence credit")
            c["eventful"] += int(row["mesh_winners"] > 0)
            c["teacher_requested"] += int(row["teacher_enabled"])
            c[receipt["loss_status"]] += 1
            c["predicted_correct"] += int(row["predicted_id"] == target)
            c["admitted"] += int(row["replay_admitted"])
            _require(not row["replay_admitted"] or receipt["loss_status"] == "scored",
                     "Unscored sequence target admitted to replay")
            _require(row["teacher_enabled"] or receipt["loss_status"] == "not_computed_by_scope",
                     "Control acquired forbidden teacher credit")
    return {k: dict(v) for k,v in kinds.items()}


def native_sequence_lesson(core, pair, key, epoch, *, full_sequence, physiology, max_ticks,
                           credit_controller=None, presentation_namespace="wave54", transition_controller=None, residual_bank=None, residual_training=None, contact_evidence=None):
    from ziwago.cortex.spiking_language import without_prediction_credit
    from ziwago.organism.trainer_handoff import data_sha256, _quiescent
    from ziwago.organism.native_slot_bundle import _inventory
    life, chem, loop = core.life, core.chemistry, core.spiking_language_loop
    _require(type(full_sequence) is bool and physiology in ("observe", "ahp_feedback", "calcium_feedback")
             and chem.is_awake and chem.phase == "awake" and not life.training_active
             and life.cfg.language_full_window and getattr(pair, "is_final", True)
             and not getattr(pair, "is_continuation", False), "Invalid native sequence lesson admission")
    _require(core.eos_token_id not in pair.response_ids and bool(pair.response_ids), "Invalid EOS sequence")
    _require(physiology != "calcium_feedback" or getattr(core,"scco_metabolic_mode","off") == "off",
             "Costed awake calcium probe cannot stack a competing native metabolic policy")
    _require(presentation_namespace in ("wave54","wave55","wave56","wave57") and
             (credit_controller is None or full_sequence and presentation_namespace == "wave55") and
             ((transition_controller is None and presentation_namespace not in ("wave56","wave57")) or
              (transition_controller is not None and full_sequence and presentation_namespace in ("wave56","wave57"))),
             "Invalid position-credit protocol")
    _require(residual_training is None or (residual_bank is None and full_sequence
        and presentation_namespace=="wave57"), "Invalid residual teacher protocol")
    loop.validate_online_learning()
    clock, replays, phases = int(chem.tick), life.replay_events, len(chem.phase_events)
    hippo_before = data_sha256(life.hippo.episodic.w_dg_ca3)
    before = data_sha256(_inventory(core)[0])
    with token_training_scope(core, max_ticks=max_ticks, balance=False, episodic_contrast=False,
                              physiology=physiology) as scope:
        life.training_active = True
        try:
            prompt = core.decode_tokens(pair.stimulus_ids).strip()
            raw = core.compute_stimulus_vec64(pair.stimulus_ids)
            q,poles,_ = core._prepare_language_query(prompt, raw, fast=True,
                hippocampal_learning_override=False, query_preparation_mode="role_address_theta")
            q = core._decoder_query(q,poles)
            prep_ticks = scope.executed_ticks
            # Snapshot initial prompt-only votes before the teacher reward.
            votes,direct = core._episodic_language_votes(q, [])
            rpe = life.training_reward(core, pair.quality_reward_hint)
            targets = [*pair.response_ids, core.eos_token_id]
            positions = []
            for pos, target in enumerate(targets):
                prefix = targets[:pos]
                if pos:
                    votes,direct = core._episodic_language_votes(q, prefix)
                teach = full_sequence or pos == 0
                tick_start = scope.executed_ticks
                # The control keeps the PHYSICAL local cortical plastic window
                # but suppresses SLL credit publication, never a fake zero loss.
                with nullcontext() if teach else without_prediction_credit(loop):
                    components,out,l5,ids = core._language_token_components(q, prefix, pos,
                        cortical_learning=True, hippocampal_learning=False,
                        episodic_votes=votes, mesh_recovery_extra_windows=0,
                        **({"residual_training":residual_training} if residual_training is not None else {}))
                scores = components["spiking"].detach().flatten()
                winners = int(loop.last_mesh_winner_count)
                predicted = ids[int(scores.argmax())] if winners > 0 and bool(scores.isfinite().all()) else None
                score_hash = data_sha256(scores) if predicted is not None else None
                if residual_bank is not None:
                    staged,activity_status=residual_bank.stage(core,prefix,pos,l5,predicted is not None,
                        core._last_mesh_context,int(chem.tick),out.presented_input)
                gain = core._language_learning_gain()
                control = credit_controller.control(target,pos,core.eos_token_id,gain) if credit_controller is not None else None
                target_rank, target_margin, competition_margin = None,None,None
                if transition_controller is not None and predicted is not None:
                    col = ids.index(target)
                    target_score = scores[col]
                    target_rank = 1+int((scores > target_score).sum())+int((scores[:col] == target_score).sum())
                    target_margin = float(target_score-scores.max())
                    if presentation_namespace=="wave57":
                        _require(len(ids)>1,"Closure competition needs another token")
                        other = max(float(scores[:col].max()) if col else -float("inf"),
                                    float(scores[col+1:].max()) if col+1<len(ids) else -float("inf"))
                        competition_margin=float(target_score)-other
                transition = (transition_controller.control(key,prefix,target,pos,core.eos_token_id,gain,predicted,
                                **({"margin":competition_margin} if presentation_namespace=="wave57" else {}))
                              if transition_controller is not None else None)
                applied_gain = (transition["applied_gain"] if transition is not None else
                                control["applied_gain"] if control is not None else gain)
                kwargs = ({"contrastive_fraction":transition["requested_fraction"]}
                          if transition is not None and transition["requested_fraction"] else {})
                update = loop.learn(out, target, ids, task_modulation=applied_gain,
                                    modulators=core.modulator_bundle(),**kwargs) if teach else None
                cue,receipt = core._language_credit_receipt(core._training_pair_id(pair), prefix, target, q, out,
                    update, address=getattr(pair,"event_address",None), episode_end=pos == len(targets)-1)
                if receipt["loss_status"] == "scored":
                    _require(predicted == receipt["predicted_before_update"] and winners > 0,
                             "Native sequence score/credit mismatch")
                # Preserve native corpus event address and add unique actual
                # presentation provenance. No effect on replay priority/selection.
                credit = credit_controller.consume(control,receipt) if control is not None else None
                receipt[f"{presentation_namespace}_presentation_id"] = f"{presentation_namespace}/{key}/{epoch}/{pos}"
                if presentation_namespace in ("wave55","wave56","wave57"):
                    receipt[f"{presentation_namespace}_admitted_tick"] = int(chem.tick)
                if transition is not None:
                    transition = transition_controller.consume(transition,receipt,update)
                    receipt[f"{presentation_namespace}_transition_kind"] = transition["kind"]
                    if presentation_namespace=="wave57":
                        receipt["wave57_boundary"]=transition["boundary"]
                        receipt["wave57_competition_margin"]=competition_margin if transition["scored"] else None
                previous = tuple(life.replay)
                if teach:
                    stored = life.record_credit(core, cue, out, receipt["loss"],
                        learning_receipt=receipt, store_hippocampus=False)
                    _require(not stored, "Sequence read-first unexpectedly stored an episode")
                admitted = any(not any(r is old for old in previous) and r.get("learning_receipt") == receipt
                               for r in life.replay)
                frames = physical_receipt(getattr(out,"zone_event_frames",()))
                ticks = scope.executed_ticks-tick_start
                _require(ticks == int(life.cfg.ticks_per_token) == len(frames), "Unmatched full physical token window")
                _require(not admitted or receipt["loss_status"] == "scored", "Unscored replay event")
                positions.append({"receipt": receipt, "teacher_enabled": teach, "predicted_id": predicted,
                    "direct_status": direct, "mesh_winners": winners, "score_sha256": score_hash,
                    "input_sha256": data_sha256(out.presented_input), "physical": frames,
                    "physiology": scope.physiology.rows[tick_start:scope.executed_ticks],
                    "ticks": ticks, "gain": applied_gain, "replay_admitted": admitted,
                    "projector_delta_norm": (update or {}).get("readout_applied_delta_norm"),
                    "mesh_update_norm": (update or {}).get("mesh_update_norm")})
                if contact_evidence is not None and admitted:
                    from ziwago.scco.contact_specialization import record_contacts
                    record,= [r for r in life.replay if r.get("learning_receipt")==receipt]
                    positions[-1]["wave63_contacts"]=record_contacts(core,out,record,contact_evidence)
                if residual_bank is not None:
                    positions[-1]["wave60_activity"]=residual_bank.consume(
                        staged,activity_status,scored=receipt["loss_status"]=="scored")
                if residual_training is not None:
                    positions[-1]["wave61_residual_learning"]=residual_training.consume(out,prefix,pos,receipt,update)
                if credit is not None:
                    positions[-1]["position_credit"] = credit
                if transition is not None:
                    positions[-1].update(transition_credit=transition,target_rank=target_rank,target_margin=target_margin)
            if residual_training is not None:
                residual_training.finish(len(positions))
            query, = scope.query_rows
            result = {"key": key, "round": epoch, "targets": targets, "positions": positions,
                      "query": query, "query_ticks": prep_ticks, "ticks": scope.executed_ticks,
                      "rpe": rpe, "full_sequence": full_sequence, "physiology_mode": physiology,
                      "prep_physiology": scope.physiology.rows[:prep_ticks], "initial_weights_sha256": before,
                      "final_weights_sha256": data_sha256(_inventory(core)[0]),
                      "hippo_dg_ca3_before": hippo_before,
                      "hippo_dg_ca3_after": data_sha256(life.hippo.episodic.w_dg_ca3)}
            _require(len(scope.physiology.rows) == scope.executed_ticks, "Incomplete native effector clock")
        finally:
            life.training_active = False
    _quiescent(core)
    _require(int(chem.tick)-clock == result["ticks"] and chem.is_awake and life.replay_events == replays
             and len(chem.phase_events) == phases, "Sequence left matched awake regime")
    return result


def _queue_snapshot(core, presentation_field="wave54_presentation_id"):
    from ziwago.organism.trainer_handoff import data_sha256
    rows = [(data_sha256(r), (r.get("learning_receipt") or {}).get(presentation_field))
            for r in core.life.replay]
    return rows


def _queue_delta(before, after, attempts):
    b, a = Counter(before), Counter(after)
    removed, added = list((b-a).elements()), list((a-b).elements())
    return {"removed": len(removed), "added": len(added),
            "old_rows_removed": sum(p is None for _,p in removed),
            "new_presentation_ids_removed": sorted(p for _,p in removed if p is not None),
            "new_rows_remaining": sum(p is not None for _,p in after),
            "removal_reconciled_with_attempts": not added and len(removed) == attempts}


def run_contextual_sequence(core, pairs, keys, baseline, *, measure, check_time, max_ticks,
                            recovery_extra_windows, rounds=3, cycles=2, retention_ticks=8):
    from ziwago.organism.native_slot_bundle import export_native_bundle
    _require(len(pairs) == len(keys) >= 2 and len(set(keys)) == len(keys)
             and type(rounds) is int and 1 <= rounds <= 4 and type(cycles) is int and 1 <= cycles <= 4
             and type(retention_ticks) is int and 1 <= retention_ticks <= 4096
             and type(max_ticks) is int and max_ticks > 0, "Invalid sequence experimental budget")
    learned = export_native_bundle(core)["export_sha256"]
    spent = 0
    def remaining():
        check_time()
        _require(spent < max_ticks, "Wave54 physical budget exhausted")
        return max_ticks-spent
    def observe(arm="baseline"):
        rows = measure("role_address_theta", probe_arm=arm)
        for row in rows.values():
            row["wave54_continuation"] = continuation_evidence(row)
        return rows
    # Recreate the Wave53 second-round state, then change ONE existing
    # effector per prompt-only evaluation. No answer drives the intervention.
    with _branch(core) as silence_start:
        silence_lessons = []
        for epoch in range(2):
            for key,pair in zip(keys,pairs,strict=True):
                row = native_onset_lesson(core,pair,reward_after=True,prep_plastic=False,contrast=False,
                    enqueue=True,max_ticks=remaining(),recovery_extra_windows=recovery_extra_windows)
                spent += row["ticks"]
                silence_lessons.append({"key":key,"round":epoch,**row})
        silent_anchor = export_native_bundle(core)["export_sha256"]
        causality = {a: observe(a) for a in ("baseline", "ahp_block_080", "gaba_tonic_075")}
        _require(export_native_bundle(core)["export_sha256"] == silent_anchor, "Causal probe changed silent state")
        causal = {"start_sha256": silence_start,"silent_anchor_sha256":silent_anchor,
                  "lessons":silence_lessons, "physical_ticks":sum(r["ticks"] for r in silence_lessons),
                  "recall":causality}
    arms = {}
    for name,(full,physiology) in ARMS.items():
        with _branch(core) as start:
            lessons, evaluations = [], []
            for epoch in range(rounds):
                for key,pair in zip(keys,pairs,strict=True):
                    row = native_sequence_lesson(core,pair,key,epoch,full_sequence=full,
                                                 physiology=physiology,max_ticks=remaining())
                    spent += row["ticks"]
                    lessons.append(row)
                recall = observe()
                evaluations.append({"round":epoch,"recall":recall,"delta":retention_delta(baseline,recall)})
            trained = evaluations[-1]["recall"]
            retention = {}
            for sleep in (False,True):
                with _branch(core) as wait_start:
                    # Enable native audit in BOTH physically matched wait arms.
                    core.life.cfg.replay_audit_enabled = True
                    waits = []
                    for cycle in range(cycles):
                        if not core.chemistry.is_awake:
                            break  # no forced wake or fabricated cycle
                        _require(remaining() >= retention_ticks, "Wave54 retention budget exhausted")
                        queue = _queue_snapshot(core)
                        row = _retention_wait(core,sleep=sleep,ticks=retention_ticks,check_time=check_time)
                        spent += retention_ticks
                        delta = _queue_delta(queue,_queue_snapshot(core),row["replay_attempts"])
                        recall = observe() if row["end_phase"] == "awake" else None
                        waits.append({**row,"cycle":cycle+1,"queue_provenance":delta,"recall":recall,
                                      "delta_from_trained":retention_delta(trained,recall) if recall else None})
                    retention["sleep" if sleep else "awake_hold"] = {"start_sha256":wait_start,"cycles":waits}
            _require(retention["sleep"]["start_sha256"] == retention["awake_hold"]["start_sha256"],
                     "Unmatched sequence retention branches")
            arms[name] = {"start_sha256":start,"full_sequence":full,"physiology_mode":physiology,
                          "lessons":lessons,"rounds":evaluations,"retention":retention,
                          "training_ticks":sum(r["ticks"] for r in lessons),
                          "credit":sequence_summary(lessons,core.eos_token_id),
                          "applied_ticks":sum(p["applied"] for l in lessons for r in l["positions"] for p in r["physiology"]),
                          "pump_extra_ca_removed":sum(z["extra_ca_removed"] for l in lessons for r in l["positions"]
                                  for p in r["physiology"] if p["applied_pump"] for z in p["outcomes"]),
                          "pump_load":sum(z["pump_load"] for l in lessons for r in l["positions"]
                                  for p in r["physiology"] if p["applied_pump"] for z in p["outcomes"])}
    schedules = [[(r["key"],r["round"],r["targets"],r["ticks"]) for r in arm["lessons"]] for arm in arms.values()]
    _require(all(s == schedules[0] for s in schedules) and all(a["start_sha256"] == learned for a in arms.values()),
             "Unmatched native sequence schedules or initial state")
    _require(export_native_bundle(core)["export_sha256"] == learned, "Sequence learned source changed")
    return {"protocol":"native_read_first_contextual_sequence_ahp_feedback", "source_restored":True,
            "initial_learned_sha256":learned,"total_physical_ticks":spent,"silence_localization":causal,
            "arms":arms,"matched_training_ticks":True,
            "matched_retention_cycles":all(len(a["retention"]["sleep"]["cycles"]) == cycles and
                len(a["retention"]["awake_hold"]["cycles"]) == cycles and
                all(r["natural_cycle"] for r in a["retention"]["sleep"]["cycles"]) and
                all(r["awake_control_valid"] for r in a["retention"]["awake_hold"]["cycles"]) for a in arms.values()),
            "release_permitted":False}
