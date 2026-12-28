"""Wave56: matched native transition credit and specific replay coverage."""
from collections import Counter
from statistics import mean
from tools.probes.causal_context_atlas import _require
from tools.probes.contextual_sequence import (
    native_sequence_lesson, continuation_evidence, sequence_summary, _queue_snapshot, _queue_delta)
from tools.probes.read_first_consolidation import _branch, _retention_wait, retention_delta
from ziwago.organism.transition_credit import TransitionPlan, TransitionCredit, KINDS, MODES
from ziwago.scco.fresh_replay import pin_fresh, fresh_replay_scope, SPECIFIC_MODE
from ziwago.scco.replay_specificity import pin_specificity

WAITS = ("awake_hold","fresh_balanced",SPECIFIC_MODE)


def transition_summary(lessons, namespace="wave56"):
    rows = {k:[] for k in KINDS}
    for l in lessons:
        for i,p in enumerate(l["positions"]):
            c,r = p["transition_credit"],p["receipt"]
            _require(c["target"]==r["target_token_id"]==l["targets"][i] and c["position"]==i
                     and c["kind"]==r[f"{namespace}_transition_kind"] and r["prefix_ids"]==l["targets"][:i]
                     and .25<=c["gain_factor"]<=1 and 0<=c["applied_gain"]<=c["native_gain"]<=2.2
                     and c["scored"]==(r["loss_status"]=="scored"), "Misaddressed transition credit")
            rows[c["kind"]].append(p)
    result = {}
    for kind,rs in rows.items():
        scored = [p for p in rs if p["receipt"]["loss_status"]=="scored"]
        counts = Counter(p["receipt"]["loss_status"] for p in rs)
        result[kind] = {"planned":len(rs),"scored":len(scored),"statuses":dict(counts),
            "correct_before_update":sum(p["predicted_id"]==p["receipt"]["target_token_id"] for p in scored),
            "mean_nll":mean(p["receipt"]["loss"] for p in scored) if scored else None,
            "mean_target_rank":mean(p["target_rank"] for p in scored) if scored else None,
            "mean_target_margin":mean(p["target_margin"] for p in scored) if scored else None,
            "gain_sum":sum(p["gain"] for p in rs),
            "contrast_requested":sum(p["transition_credit"]["requested_fraction"]>0 for p in rs),
            "contrast_applied":sum(bool(p["transition_credit"]["native_contrast"])
                                   and p["transition_credit"]["native_contrast"]["applied_fraction"]>0 for p in rs)}
    return result


def evaluated_panel(panel,plan):
    """Call only AFTER native prompt-only evaluation; never send references back."""
    for k,r in panel.items():
        evidence = continuation_evidence(r)
        r["wave56_continuation"] = evidence
        if r["split"]!="train":
            continue
        key = k.removeprefix("train/")
        seq = plan.sequences[key]
        _require(tuple(tuple(t) for t in r["expected_ids"])==(seq[:-1],),
                 "Evaluation target differs from training plan")
        kinds = [plan.kind(key,seq[:pos],t,pos,plan.eos) for pos,t in enumerate(seq)]
        distinct = [pos for pos,kind in enumerate(kinds) if kind=="distinct_transition"]
        prefix = evidence["prefix_length"]
        r["wave56_distinct_transition"] = {"available":evidence["available"],"planned":len(distinct),
            "committed_with_correct_prefix":sum(pos<prefix for pos in distinct) if prefix is not None else None,
            "positions":distinct}
    return panel


def run_transition_replay(core,pairs,keys,baseline,*,measure,check_time,max_ticks,
                          rounds=3, cycles=4, retention_ticks=8, closure=False, competition=False, competition_replication=False, shared=False, shared_replication=False):
    from ziwago.organism.native_slot_bundle import export_native_bundle
    _require(len(pairs)==len(keys)>=2 and len(set(keys))==len(keys)
             and type(rounds) is int and 1<=rounds<=4 and type(cycles) is int and 1<=cycles<=(8 if closure else 4) and type(closure) is bool
             and type(competition) is bool and type(competition_replication) is bool
             and (not competition or closure and len(pairs)>=4)
             and (not competition_replication or competition)
             and type(shared) is bool and type(shared_replication) is bool
             and (not shared or closure and not competition and len(pairs)>=4)
             and (not shared_replication or shared)
             and type(retention_ticks) is int and 1<=retention_ticks<=4096
             and type(max_ticks) is int and max_ticks>0, "Invalid Wave56 schedule")
    plan = TransitionPlan(dict(zip(keys,(p.response_ids for p in pairs),strict=True)),core.eos_token_id)
    kinds = {key:[plan.kind(key,seq[:pos],t,pos,plan.eos) for pos,t in enumerate(seq)]
             for key,seq in plan.sequences.items()}
    _require(any("distinct_transition" in k for k in kinds.values()), "No supervised distinct transition")
    namespace="wave57" if closure else "wave56"
    modes,wait_modes,controller_type,pin = MODES,WAITS,TransitionCredit,pin_specificity
    if closure:
        from ziwago.organism.closure_credit import ClosureCredit,MODES as CLOSURE_MODES
        from ziwago.scco.closure_specificity import pin_closure
        from ziwago.scco.fresh_replay import CLOSURE_MODE
        from tools.probes.sequence_closure import annotate_closure,boundary_summary
        # The focused experiment isolates gain from contrast; the four-case
        # predeclared wider experiment compares the full policy with Wave56.
        modes = CLOSURE_MODES if len(pairs)==2 else ("wave56","closure_contrast")
        wait_modes = ("awake_hold",SPECIFIC_MODE,CLOSURE_MODE)
        controller_type,pin=ClosureCredit,pin_closure
        annotate_closure(evaluated_panel(baseline,plan))
        if competition:
            from ziwago.organism.episodic_competition import EpisodicCompetitionCredit, MODES as EPISODIC_MODES
            from ziwago.scco.episodic_replay import EPISODIC_MODE,PERSISTENT_MODE
            from tools.probes.episodic_competition import annotate_competition,competition_summary,opportunity_summary
            modes=EPISODIC_MODES if not competition_replication else ("closure_balance","episodic_competition")
            wait_modes=("awake_hold",SPECIFIC_MODE,EPISODIC_MODE,PERSISTENT_MODE)
            controller_type=EpisodicCompetitionCredit
            annotate_competition(baseline,plan)
        if shared:
            from ziwago.organism.shared_interference import SharedInterferenceCredit, MODES as SHARED_MODES
            from ziwago.scco.episodic_replay import PERSISTENT_MODE
            from ziwago.scco.replay_mass import MASS_CAP
            from tools.probes.episodic_competition import annotate_competition,opportunity_summary
            from tools.probes.shared_interference import credit_summary,reinstatement_comparison,mass_match
            controller_type=SharedInterferenceCredit
            modes=SHARED_MODES if not shared_replication else ("closure_contrast","shared_margin")
            wait_modes=("awake_hold",SPECIFIC_MODE,PERSISTENT_MODE)
            annotate_competition(baseline,plan)
    learned = export_native_bundle(core)["export_sha256"]
    spent = 0
    def remaining():
        check_time()
        _require(spent < max_ticks,"Wave56 physical budget exhausted")
        return max_ticks-spent
    def observe(probe_arm="baseline"):
        panel=evaluated_panel(measure("role_address_theta",**({"probe_arm":probe_arm} if shared else {})),plan)
        if closure:
            annotate_closure(panel)
        return annotate_competition(panel,plan) if competition or shared else panel
    def snapshot():
        return _queue_snapshot(core,f"{namespace}_presentation_id")
    arms = {}
    for mode in modes:
        with _branch(core) as start:
            controller = controller_type(plan,mode)
            first_tick = int(core.chemistry.tick)
            lessons,evaluations = [],[]
            _require(all(pid is None for _,pid in snapshot()),"Wave56 source already has current cohort")
            for epoch in range(rounds):
                for key,pair in zip(keys,pairs,strict=True):
                    row = native_sequence_lesson(core,pair,key,epoch,full_sequence=True,
                        physiology="calcium_feedback",max_ticks=remaining(),
                        transition_controller=controller,presentation_namespace=namespace)
                    spent += row["ticks"]
                    lessons.append(row)
                recall = observe()
                evaluations.append({"round":epoch,"recall":recall,"delta":retention_delta(baseline,recall)})
            fresh = pin_fresh(core.life.replay,first_tick=first_tick,final_tick=int(core.chemistry.tick),
                              namespace=namespace)
            admitted = {p["receipt"][f"{namespace}_presentation_id"]:p["receipt"]
                        for l in lessons for p in l["positions"] if p["replay_admitted"]}
            specificity = pin(core.life.replay,fresh,admitted)
            trained = evaluations[-1]["recall"]
            reinstatement = None
            if shared:
                panels={"prefix_observe":trained,
                        "prefix_reinstate":observe("prefix_reinstate"),
                        "prefix_query_control":observe("prefix_query_control")}
                reinstatement={"panels":panels,"summary":reinstatement_comparison(panels)}
            retention = {}
            for wait in wait_modes:
                with _branch(core) as wait_start:
                    cfg = core.life.cfg
                    cfg.replay_qualification_enabled = True
                    cfg.replay_audit_enabled = True
                    _require(not (cfg.replay_balanced_enabled or cfg.replay_resilience_enabled
                                  or cfg.replay_homeostasis_enabled),"Conflicting Wave56 replay policy")
                    with fresh_replay_scope(core,"fresh_balanced" if wait=="awake_hold" else wait,
                            fresh,namespace=namespace,specificity=specificity,wave58=competition or shared,
                            mass_cap=MASS_CAP if shared and wait!="awake_hold" else None) as scope:
                        waits = []
                        for cycle in range(cycles):
                            if not core.chemistry.is_awake:
                                break
                            _require(remaining()>=retention_ticks,"Wave56 retention budget exhausted")
                            before = snapshot()
                            def available():
                                rows=scope.opportunities(core.moe_cortex.columns,core.life.replay,cfg.replay_transfer)
                                return {"rows":rows,**opportunity_summary(rows)}
                            before_opportunity=available() if competition or shared else None
                            a,b,c = len(scope.captures),len(scope.scans),len(scope.energy)
                            row = _retention_wait(core,sleep=wait!="awake_hold",ticks=retention_ticks,check_time=check_time)
                            spent += retention_ticks
                            captures=scope.captures[a:]
                            delta=_queue_delta(before,snapshot(),row["replay_attempts"])
                            _require(len(captures)==row["replay_attempts"] and delta["removal_reconciled_with_attempts"]
                                and sorted(r["presentation_id"] for r in captures if r["selected"]=="fresh")
                                    == delta["new_presentation_ids_removed"],"Unreconciled Wave56 physical replay")
                            after_opportunity=available() if competition or shared else None
                            recall=observe() if row["end_phase"]=="awake" else None
                            waits.append({**row,"cycle":cycle+1,"queue_provenance":delta,
                                "native_captures":captures,"native_scans":scope.scans[b:],"energy":scope.energy[c:],
                                "recall":recall,"delta_from_trained":retention_delta(trained,recall) if recall else None})
                            if competition or shared:
                                waits[-1]["opportunity_before"]=before_opportunity
                                waits[-1]["opportunity_after"]=after_opportunity
                        retention[wait] = {"start_sha256":wait_start,"cycles":waits,
                            "positive_by_cohort":dict(scope.positives),
                            **scope.specificity.summary()}
                        if shared:
                            retention[wait]["applied_transfer_l1"]=sum(
                                c["transfer"]["applied_transfer_l1"] for c in scope.captures)
                            retention[wait]["mass_cap"]=scope.mass_cap
                            _require(scope.mass_cap is None or abs(scope.applied_mass-retention[wait]["applied_transfer_l1"])<1e-9,
                                     "Unreconciled actual transfer mass")

            _require(len({r["start_sha256"] for r in retention.values()})==1,"Unmatched specific replay branches")
            arms[mode] = {"start_sha256":start,"lessons":lessons,"rounds":evaluations,"retention":retention,
                          "fresh_cohort":fresh,"specificity":specificity,"admitted_presentations":len(admitted),
                          "training_ticks":sum(r["ticks"] for r in lessons),
                          "credit":sequence_summary(lessons,core.eos_token_id),
                          "transition_credit":transition_summary(lessons,namespace)}
            if closure and not shared:
                arms[mode]["boundary_credit"]=boundary_summary(lessons)
            if competition:
                arms[mode]["competition_credit"]=competition_summary(lessons)
            if shared:
                arms[mode]["shared_credit"]=credit_summary(lessons)
                arms[mode]["reinstatement"]=reinstatement
                arms[mode]["mass_match"]=mass_match(retention)

    schedules = [[(r["key"],r["round"],r["targets"],r["ticks"]) for r in a["lessons"]] for a in arms.values()]
    _require(all(s==schedules[0] for s in schedules) and all(a["start_sha256"]==learned for a in arms.values()),
             "Unmatched transition training schedules")
    _require(export_native_bundle(core)["export_sha256"]==learned,"Wave56 learned source changed")
    return {"protocol":"native_shared_interference_reinstatement" if shared else "native_episodic_competition_persistence" if competition else "native_sequence_closure_retention" if closure else "native_content_transition_credit_specific_replay","source_restored":True,
            "initial_learned_sha256":learned,"total_physical_ticks":spent,"arms":arms,
            "train_transition_kinds":kinds,"matched_training_ticks":True,
            "matched_retention_cycles":all(len(r["cycles"])==cycles and all(
                w["awake_control_valid"] if name=="awake_hold" else w["natural_cycle"] for w in r["cycles"])
                for a in arms.values() for name,r in a["retention"].items()),
            "release_permitted":False}
