"""Wave55: factorial credit and fresh replay experiment from a pinned learned state."""
from collections import Counter
from tools.probes.causal_context_atlas import _require
from tools.probes.contextual_sequence import (
    native_sequence_lesson, continuation_evidence, sequence_summary, _queue_snapshot, _queue_delta)
from tools.probes.read_first_consolidation import _branch, _retention_wait, retention_delta
from ziwago.organism.position_credit import PositionCreditBalance
from ziwago.scco.fresh_replay import pin_fresh, fresh_replay_scope, MODES


def run_position_credit_replay(core,pairs,keys,baseline,*,measure,check_time,max_ticks,
                               rounds=3, cycles=2, retention_ticks=8):
    from ziwago.organism.native_slot_bundle import export_native_bundle
    _require(len(pairs) == len(keys) >= 2 and len(set(keys)) == len(keys)
             and type(rounds) is int and 1 <= rounds <= 4 and type(cycles) is int and 1 <= cycles <= 4
             and type(retention_ticks) is int and 1 <= retention_ticks <= 4096
             and type(max_ticks) is int and max_ticks > 0, "Invalid Wave55 schedule")
    learned = export_native_bundle(core)["export_sha256"]
    spent = 0
    def remaining():
        check_time()
        _require(spent < max_ticks, "Wave55 physical budget exhausted")
        return max_ticks-spent
    def observe():
        panel = measure("role_address_theta")
        for r in panel.values():
            r["wave55_continuation"] = continuation_evidence(r)
        return panel
    def snapshot():
        return _queue_snapshot(core,"wave55_presentation_id")
    arms = {}
    for enabled in (False,True):
        name = "position_aware" if enabled else "native"
        with _branch(core) as start:
            controller = PositionCreditBalance(enabled=enabled)
            first_tick = int(core.chemistry.tick)
            lessons, evaluations = [], []
            _require(all(pid is None for _,pid in snapshot()), "Wave55 source already contains fresh cohort")
            for epoch in range(rounds):
                for key,pair in zip(keys,pairs,strict=True):
                    row = native_sequence_lesson(core,pair,key,epoch,full_sequence=True,
                        physiology="calcium_feedback",max_ticks=remaining(),
                        credit_controller=controller,presentation_namespace="wave55")
                    spent += row["ticks"]
                    lessons.append(row)
                recall = observe()
                evaluations.append({"round":epoch,"recall":recall,"delta":retention_delta(baseline,recall)})
            fresh = pin_fresh(core.life.replay,first_tick=first_tick,final_tick=int(core.chemistry.tick))
            admitted = {p["receipt"]["wave55_presentation_id"]:p["receipt"]["wave55_admitted_tick"]
                        for l in lessons for p in l["positions"] if p["replay_admitted"]}
            _require(all(admitted.get(k) == v for k,v in fresh.items()), "Invalid cohort admission")
            trained = evaluations[-1]["recall"]
            retention = {}
            for mode in ("awake_hold",*MODES):
                with _branch(core) as wait_start:
                    cfg = core.life.cfg
                    # Both replay policies use exactly the same qualified
                    # native capture kernel, energy floor, audit and cadence.
                    cfg.replay_qualification_enabled = True
                    cfg.replay_audit_enabled = True
                    _require(not (cfg.replay_balanced_enabled or cfg.replay_resilience_enabled
                                  or cfg.replay_homeostasis_enabled), "Conflicting replay policy")
                    with fresh_replay_scope(core, "qualified_priority" if mode == "awake_hold" else mode,fresh) as scope:
                        waits = []
                        for cycle in range(cycles):
                            if not core.chemistry.is_awake:
                                break
                            _require(remaining() >= retention_ticks, "Wave55 retention budget exhausted")
                            before = snapshot()
                            a,b,c = len(scope.captures),len(scope.scans),len(scope.energy)
                            row = _retention_wait(core,sleep=mode != "awake_hold",ticks=retention_ticks,check_time=check_time)
                            spent += retention_ticks
                            captures = scope.captures[a:]
                            delta = _queue_delta(before,snapshot(),row["replay_attempts"])
                            _require(len(captures) == row["replay_attempts"] and delta["removal_reconciled_with_attempts"],
                                     "Wave55 replay ledger differs from physical attempts")
                            _require(sorted(r["presentation_id"] for r in captures if r["selected"] == "fresh")
                                     == delta["new_presentation_ids_removed"], "Fresh replay provenance mismatch")
                            recall = observe() if row["end_phase"] == "awake" else None
                            waits.append({**row,"cycle":cycle+1,"queue_provenance":delta,
                                "native_captures":captures,"native_scans":scope.scans[b:],"energy":scope.energy[c:],
                                "recall":recall,"delta_from_trained":retention_delta(trained,recall) if recall else None})
                        retention[mode] = {"start_sha256":wait_start,"cycles":waits,
                            "positive_by_cohort":dict(scope.positives),
                            "attempts_by_cohort":dict(Counter(r["selected"] for r in scope.captures))}
            _require(len({r["start_sha256"] for r in retention.values()}) == 1, "Unmatched replay branches")
            arms[name] = {"start_sha256":start,"lessons":lessons,"rounds":evaluations,"retention":retention,
                          "fresh_cohort":fresh,"admitted_presentations":len(admitted),
                          "training_ticks":sum(r["ticks"] for r in lessons),
                          "credit":sequence_summary(lessons,core.eos_token_id)}
    schedules = [[(r["key"],r["round"],r["targets"],r["ticks"]) for r in a["lessons"]] for a in arms.values()]
    _require(schedules[0] == schedules[1] and all(a["start_sha256"] == learned for a in arms.values()),
             "Unmatched position training schedules")
    _require(export_native_bundle(core)["export_sha256"] == learned, "Wave55 learned source changed")
    return {"protocol":"native_position_credit_fresh_replay","source_restored":True,
            "initial_learned_sha256":learned,"total_physical_ticks":spent,"arms":arms,
            "matched_training_ticks":True,
            "matched_retention_cycles":all(len(r["cycles"]) == cycles and all(
                w["awake_control_valid"] if name=="awake_hold" else w["natural_cycle"] for w in r["cycles"])
                for a in arms.values() for name,r in a["retention"].items()),
            "release_permitted":False}
