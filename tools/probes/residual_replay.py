"""Wave60 matched native episode-context and release-paced replay experiment."""
from collections import Counter
from statistics import mean
from tools.probes.causal_context_atlas import _require
from tools.probes.contextual_sequence import native_sequence_lesson,_queue_snapshot,_queue_delta
from tools.probes.transition_replay import evaluated_panel,transition_summary
from tools.probes.sequence_closure import annotate_closure,boundary_summary
from tools.probes.episodic_competition import annotate_competition,opportunity_summary
from tools.probes.read_first_consolidation import _branch,_retention_wait,retention_delta
from ziwago.organism.transition_credit import TransitionPlan
from ziwago.organism.closure_credit import ClosureCredit
from ziwago.organism.episodic_residual import ResidualBank,ARMS,MIN_RESIDUAL,BLEND
from ziwago.scco.fresh_replay import pin_fresh,fresh_replay_scope
from ziwago.scco.closure_specificity import pin_closure
from ziwago.scco.episodic_replay import PERSISTENT_MODE
from ziwago.scco.replay_mass import MASS_CAP,MASS_TOL
from ziwago.scco.replay_pacing import released_mass

WAITS=("awake_hold","frontloaded_persistent","paced_persistent","paced_mass_fair")


def compact_trace(output):
    return [{"position":r["position"],"prefix":r["prefix"],
             "event":r.get("mesh_event_available",False),"decision":r.get("decision",{}),
             "fingerprints":r.get("wave50_discrimination",{}),
             "residual":r.get("context",{}).get("wave60_residual")}
            for r in output.get("token_evidence_trace",[])]


def residual_comparison(panels,trained_tick):
    _require(set(panels)==set(ARMS),"Incomplete residual controls")
    passive=panels["residual_observe"]
    result={}
    for arm,panel in panels.items():
        counts=Counter()
        cosines,stored_ratios,live_ratios=[],[],[]
        comparable=Counter()
        for key,row in panel.items():
            ref=passive[key]
            split=row["split"]
            counts[split+"_cases"]+=1
            counts[split+"_correct"]+=int(row["status"]=="correct")
            baseline={(r["position"],tuple(r["prefix"])):r for r in ref["wave60_trace"]}
            for r in row["wave60_trace"]:
                receipt=r["residual"]
                if receipt is None:
                    counts["missing_ledger"]+=1
                    continue
                _require(receipt["arm"]==arm and abs(receipt["norm_before"]-receipt["norm_after"])<=1e-5,
                         "Residual changed native cue amplitude")
                counts[receipt["status"]]+=1
                if receipt["residual_cosine"] is not None:
                    cosines.append(receipt["residual_cosine"])
                    stored_ratios.append(receipt["stored_ratio"])
                    live_ratios.append(receipt["live_ratio"])
                    _require(receipt["stored_ratio"]>=MIN_RESIDUAL and receipt["live_ratio"]>=MIN_RESIDUAL
                             and receipt["max_abs_basis_cosine"]<1e-5,
                             "Residual not orthogonal or supported")
                if receipt["stored_activity"] is not None:
                    _require(receipt["stored_activity"]["last_tick"]<=trained_tick,
                             "Read-only recall accessed a newly recorded activity")
                if receipt["status"]=="applied":
                    _require(arm!="residual_observe" and r["position"]>0
                             and 0<receipt["alpha"]<=BLEND and receipt["stored_activity"] is not None,
                             "Unsupported residual intervention")
                else:
                    _require(receipt["alpha"]==0,"Abstention changed apical cue")
                other=baseline.get((r["position"],tuple(r["prefix"])))
                if other is None:
                    continue
                comparable["prefix"]+=1
                for field in ("presented_mesh_input_sha256","raw_mesh_scores_sha256"):
                    a,b=r["fingerprints"].get(field),other["fingerprints"].get(field)
                    if a is not None and b is not None:
                        comparable[field+"_comparable"]+=1
                        comparable[field+"_different"]+=int(a!=b)
                if r["position"]==0:
                    _require(r["fingerprints"]==other["fingerprints"],"Changed matched onset")
                    comparable["onset_equal"]+=1
        result[arm]={"counts":dict(counts),"comparable":dict(comparable),
                     "mean_stored_live_cosine":mean(cosines) if cosines else None,
                     "mean_stored_residual_ratio":mean(stored_ratios) if stored_ratios else None,
                     "mean_live_residual_ratio":mean(live_ratios) if live_ratios else None,
                     "executed_ticks":sum(r["executed_ticks"] for r in panel.values())}
    pair=Counter()
    for key,row in panels["residual_stored"].items():
        live={(r["position"],tuple(r["prefix"])):r for r in panels["residual_live"][key]["wave60_trace"]}
        for r in row["wave60_trace"]:
            other=live.get((r["position"],tuple(r["prefix"])))
            if other is None:
                continue
            pair["common_prefix"]+=1
            both=all(x["residual"] is not None and x["residual"]["status"]=="applied" for x in (r,other))
            pair["both_applied"]+=int(both)
            for field in ("presented_mesh_input_sha256","raw_mesh_scores_sha256"):
                a,b=r["fingerprints"].get(field),other["fingerprints"].get(field)
                if a is not None and b is not None:
                    pair[field+"_comparable"]+=1
                    pair[field+"_different"]+=int(a!=b)
                    if both:
                        pair[field+"_both_applied_different"]+=int(a!=b)
    return {"arms":result,"stored_vs_live":dict(pair)}


def replay_summary(retention):
    out={}
    for label,branch in retention.items():
        cumulative=0.
        distinct=Counter()
        per_cycle=[]
        for w in branch["cycles"]:
            captures=w["native_captures"]
            mass=sum(c["transfer"]["applied_transfer_l1"] for c in captures)
            cumulative+=mass
            per_cycle.append(mass)
            for c in captures:
                if c["positive"] and c["selected"]=="fresh" and c["specificity"]["lane"]=="distinct":
                    distinct[c["specificity"]["event_id"]]+=c["transfer"]["applied_transfer_l1"]
        _require(abs(cumulative-branch["applied_transfer_l1"])<1e-8,"Unreconciled retention mass")
        out[label]={"per_cycle_l1":per_cycle,"total_l1":cumulative,
                    "positive_cycles":sum(x>0 for x in per_cycle),
                    "distinct_mass_by_event":dict(distinct),"distinct_events":len(distinct),
                    "reached_cap":label!="awake_hold" and abs(cumulative-MASS_CAP)<=MASS_TOL}
    for label in WAITS[1:]:
        _require(out[label]["total_l1"]<=MASS_CAP+MASS_TOL,"Exceeded native replay cap")
    matches={}
    for a,b in (("frontloaded_persistent","paced_persistent"),
                ("paced_persistent","paced_mass_fair"),("frontloaded_persistent","paced_mass_fair")):
        diff=abs(out[a]["total_l1"]-out[b]["total_l1"])
        matches[a+"__"+b]={"difference":diff,"matched":out[a]["reached_cap"] and out[b]["reached_cap"] and diff<=MASS_TOL}
    return {"by_branch":out,"mass_comparisons":matches}


def run_residual_replay(core,pairs,keys,baseline,*,measure,check_time,max_ticks,
                        rounds=3,cycles=6,retention_ticks=8):
    from ziwago.organism.native_slot_bundle import export_native_bundle
    _require(len(pairs)==len(keys)>=4 and len(set(keys))==len(keys)
             and type(rounds) is int and 1<=rounds<=3 and type(cycles) is int and 2<=cycles<=8
             and type(retention_ticks) is int and 1<=retention_ticks<=4096
             and type(max_ticks) is int and max_ticks>0,"Invalid Wave60 schedule")
    plan=TransitionPlan(dict(zip(keys,(p.response_ids for p in pairs),strict=True)),core.eos_token_id)
    bank=ResidualBank(core)
    learned=export_native_bundle(core)["export_sha256"]
    spent=0
    def remaining():
        check_time()
        _require(spent<max_ticks,"Wave60 physical budget exhausted")
        return max_ticks-spent
    def annotate(panel):
        return annotate_competition(annotate_closure(evaluated_panel(panel,plan)),plan)
    def observe(arm="baseline"):
        return annotate(measure("role_address_theta",**({"probe_arm":arm,"residual_bank":bank} if arm in ARMS else {})))
    def panel_comparison(passive=None):
        panels={"residual_observe":observe("residual_observe") if passive is None else passive,
                "residual_stored":observe("residual_stored"),"residual_live":observe("residual_live")}
        return {"panels":panels,"summary":residual_comparison(panels,trained_tick)}
    def snapshot():
        return _queue_snapshot(core,"wave57_presentation_id")
    annotate(baseline)
    with _branch(core) as start:
        controller=ClosureCredit(plan,"closure_contrast")
        first_tick=int(core.chemistry.tick)
        _require(all(pid is None for _,pid in snapshot()),"Wave60 source already has current cohort")
        lessons,evaluations=[],[]
        for epoch in range(rounds):
            for key,pair in zip(keys,pairs,strict=True):
                row=native_sequence_lesson(core,pair,key,epoch,full_sequence=True,
                    physiology="calcium_feedback",max_ticks=remaining(),transition_controller=controller,
                    presentation_namespace="wave57",residual_bank=bank)
                spent+=row["ticks"]
                lessons.append(row)
            recall=observe()
            evaluations.append({"round":epoch,"recall":recall,"delta":retention_delta(baseline,recall)})
        trained_tick=int(core.chemistry.tick)
        sealed=bank.seal()
        fresh=pin_fresh(core.life.replay,first_tick=first_tick,final_tick=trained_tick,namespace="wave57")
        admitted={p["receipt"]["wave57_presentation_id"]:p["receipt"]
                  for l in lessons for p in l["positions"] if p["replay_admitted"]}
        specificity=pin_closure(core.life.replay,fresh,admitted)
        trained=evaluations[-1]["recall"]
        reinstatement=panel_comparison()
        # Passive residual observation must be behaviorally identical to the
        # normal baseline at the same trained anchor, not an added cue.
        for key,row in trained.items():
            passive=reinstatement["panels"]["residual_observe"][key]
            _require(all(row[k]==passive[k] for k in ("status","surface_ids","decoder_ids","executed_ticks"))
                     and [(r["position"],r["prefix"],r["fingerprints"]) for r in row["wave60_trace"]]
                     ==[(r["position"],r["prefix"],r["fingerprints"]) for r in passive["wave60_trace"]],
                     "Passive residual observer changed native generation")
        retention={}
        for wait in WAITS:
            with _branch(core) as wait_start:
                cfg=core.life.cfg
                cfg.replay_qualification_enabled=cfg.replay_audit_enabled=True
                _require(not (cfg.replay_balanced_enabled or cfg.replay_resilience_enabled or cfg.replay_homeostasis_enabled),
                         "Conflicting Wave60 replay policy")
                paced=wait.startswith("paced")
                with fresh_replay_scope(core,"fresh_balanced" if wait=="awake_hold" else PERSISTENT_MODE,
                        fresh,namespace="wave57",specificity=specificity,wave58=True,
                        mass_cap=None if wait=="awake_hold" else MASS_CAP,
                        pace_cycles=cycles if paced else None,
                        pace_cycle_ticks=retention_ticks if paced else None,
                        event_mass_fair=wait=="paced_mass_fair") as scope:
                    waits=[]
                    for cycle in range(1,cycles+1):
                        if not core.chemistry.is_awake:
                            break
                        _require(remaining()>=retention_ticks,"Wave60 retention ticks exhausted")
                        release=scope.begin_cycle(cycle) if paced else None
                        before=snapshot()
                        def available():
                            rows=scope.opportunities(core.moe_cortex.columns,core.life.replay,cfg.replay_transfer)
                            return {"rows":rows,**opportunity_summary(rows)}
                        before_opportunity=available()
                        a,b,c=len(scope.captures),len(scope.scans),len(scope.energy)
                        row=_retention_wait(core,sleep=wait!="awake_hold",ticks=retention_ticks,check_time=check_time)
                        spent+=retention_ticks
                        captures=scope.captures[a:]
                        delta=_queue_delta(before,snapshot(),row["replay_attempts"])
                        _require(len(captures)==row["replay_attempts"] and delta["removal_reconciled_with_attempts"]
                            and sorted(r["presentation_id"] for r in captures if r["selected"]=="fresh")
                                ==delta["new_presentation_ids_removed"],"Unreconciled Wave60 replay")
                        if paced:
                            _require(scope.applied_mass<=released_mass(MASS_CAP,cycle,cycles)+MASS_TOL,
                                     "Replay exceeded released cycle allowance")
                        after_opportunity=available()
                        recall=observe("residual_observe") if row["end_phase"]=="awake" else None
                        waits.append({**row,"cycle":cycle,"release":release,"queue_provenance":delta,
                            "native_captures":captures,"native_scans":scope.scans[b:],"energy":scope.energy[c:],
                            "opportunity_before":before_opportunity,"opportunity_after":after_opportunity,
                            "cumulative_actual_l1":scope.applied_mass,"recall":recall,
                            "delta_from_trained":retention_delta(trained,recall) if recall else None})
                    final_comparison=panel_comparison(waits[-1]["recall"]) if waits and waits[-1]["recall"] else None
                    retention[wait]={"start_sha256":wait_start,"cycles":waits,
                        "applied_transfer_l1":sum(c["transfer"]["applied_transfer_l1"] for c in scope.captures),
                        "mass_cap":scope.mass_cap,"pace_cycles":scope.pace_cycles,
                        "event_mass_fair":scope.event_mass_fair,"actual_distinct_mass":dict(scope.distinct_mass),
                        "positive_by_cohort":dict(scope.positives),**scope.specificity.summary(),
                        "final_residual":final_comparison}
        _require(len({r["start_sha256"] for r in retention.values()})==1,"Unmatched Wave60 retention branches")
        _require(bank.summary()==sealed,"Sealed past activity bank changed")
        result={"start_sha256":start,"lessons":lessons,"rounds":evaluations,"training_ticks":sum(r["ticks"] for r in lessons),
                "transition_credit":transition_summary(lessons,"wave57"),"boundary_credit":boundary_summary(lessons),
                "bank":sealed,"trained_tick":trained_tick,"fresh_cohort":fresh,"specificity":specificity,
                "reinstatement":reinstatement,"retention":retention,"replay":replay_summary(retention)}
    _require(start==learned and export_native_bundle(core)["export_sha256"]==learned,"Wave60 learned source changed")
    return {"protocol":"native_episodic_residual_budget_paced_replay","source_restored":True,
            "release_permitted":False,"total_physical_ticks":spent,"initial_learned_sha256":learned,
            "matched_retention_cycles":all(len(r["cycles"])==cycles and all(
                w["awake_control_valid"] if name=="awake_hold" else w["natural_cycle"] for w in r["cycles"])
                for name,r in retention.items()),"experiment":result}
