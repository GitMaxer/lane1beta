"""Wave61: separate causal residual learning and native capacity-replay controls."""
from collections import Counter
from copy import deepcopy
from tools.probes.causal_context_atlas import _require
from tools.probes.contextual_sequence import native_sequence_lesson,_queue_snapshot,_queue_delta
from tools.probes.transition_replay import evaluated_panel,transition_summary
from tools.probes.sequence_closure import annotate_closure,boundary_summary
from tools.probes.episodic_competition import annotate_competition,opportunity_summary
from tools.probes.read_first_consolidation import _branch,_retention_wait,retention_delta
from tools.probes.residual_replay import residual_comparison
from ziwago.organism.transition_credit import TransitionPlan
from ziwago.organism.closure_credit import ClosureCredit
from ziwago.organism.episodic_residual import ResidualBank,ARMS
from ziwago.organism.residual_learning import ResidualLearningSession
from ziwago.scco.fresh_replay import pin_fresh,fresh_replay_scope
from ziwago.scco.closure_specificity import pin_closure
from ziwago.scco.episodic_replay import PERSISTENT_MODE
from ziwago.scco.replay_mass import MASS_CAP,MASS_TOL
from ziwago.scco.replay_pacing import released_mass

CAPACITY=("paced_persistent","paced_capacity_strict","paced_capacity_borrow")
LEAD_CAPACITY=("paced_persistent","paced_fixed_lead","paced_adaptive_lead")
AGREEMENT_ARMS=("residual_observe","residual_stored","residual_stored_agreement")
CONTACT_CAPACITY=("paced_adaptive_lead","paced_post_strict","paced_post_fallback")
CODEC_ARMS=("residual_observe","residual_stored_agreement","residual_stored_codec")
ALLOCATION_CAPACITY=("paced_adaptive_lead","paced_post_fallback","paced_post_capacity","paced_post_adaptive")
SPECIFICITY_CAPACITY=("paced_post_capacity","paced_post_adaptive","paced_post_specificity",
                      "matched_post_capacity","matched_post_specificity")
MATCHED_CAP=.08
READOUT_CAPACITY=("paced_post_capacity","paced_post_specificity")
CONCENTRATION_CAPACITY=(*READOUT_CAPACITY,"paced_post_leverage")
COVERAGE_CAPACITY=(*CONCENTRATION_CAPACITY,"paced_post_coverage")


def training_summary(lessons):
    counts=Counter(); fields=Counter()
    for lesson in lessons:
        for p in lesson["positions"]:
            r=p["wave61_residual_learning"]
            counts[r["residual"]["status"]]+=1
            counts["loss_"+r["loss_status"]]+=1
            counts["physical_eligibility_ticks"]+=len(r["eligibility"])
            counts["credited_ticks"]+=r["credited_ticks"]
            if r["residual"]["status"]=="applied":
                counts["applied_scored"]+=int(r["loss_status"]=="scored")
                counts["applied_credited_ticks"]+=r["credited_ticks"]
                for key,value in r["native_update"].items():
                    if value is not None:
                        fields[key]+=value
    return {"counts":dict(counts),"native_update_sums_on_applied":dict(fields)}


def teacher_comparison(arms):
    result={}
    first,second,third=arms
    for a,b in ((first,second),(first,third),(second,third)):
        counts=Counter(); first=None; first_onset=True
        for l,m in zip(arms[a]["lessons"],arms[b]["lessons"],strict=True):
            _require(l["key"]==m["key"] and l["targets"]==m["targets"] and l["ticks"]==m["ticks"],
                     "Unmatched residual teacher lessons")
            for p,q in zip(l["positions"],m["positions"],strict=True):
                x,y=p["wave61_residual_learning"],q["wave61_residual_learning"]
                _require(x["prefix"]==y["prefix"] and x["physical_ticks"]==y["physical_ticks"],
                         "Unmatched residual teacher clocks")
                diff={"input":p["input_sha256"]!=q["input_sha256"],
                      "score":p["score_sha256"]!=q["score_sha256"],
                      "eligibility":x["eligibility"]!=y["eligibility"],
                      "native_update":x["native_update"]!=y["native_update"]}
                if first_onset:
                    _require(x["position"]==0 and not any(diff.values()),"Residual arm changed common initial onset")
                    first_onset=False
                applied=x["residual"]["status"]=="applied" or y["residual"]["status"]=="applied"
                counts["matched_positions"]+=1
                counts["either_applied"]+=int(applied)
                counts["both_applied"]+=int(x["residual"]["status"]==y["residual"]["status"]=="applied")
                for k,v in diff.items():
                    counts[k+"_different"]+=int(v)
                    if applied:
                        counts[k+"_different_when_applied"]+=int(v)
                if applied and first is None:
                    first={"key":l["key"],"position":x["position"],"differences":diff,
                           "arms":{a:x,b:y},"preceding_positions_equal":not any(counts[k+"_different"]-int(v) for k,v in diff.items())}
        result[a+"__"+b]={"counts":dict(counts),"first_intervention":first,
                           "later_histories_may_diverge":True}
    return result


def capacity_summary(branches):
    result={}
    for name,b in branches.items():
        rows=[c for w in b["cycles"] for c in w["native_captures"]]
        receipts=[c["capacity"] for c in rows if "capacity" in c]
        masses=[sum(c["transfer"]["applied_transfer_l1"] for c in w["native_captures"]) for w in b["cycles"]]
        total=sum(masses)
        cap=b.get("mass_cap",MASS_CAP)
        _require(abs(total-b["applied_transfer_l1"])<1e-8 and total<=cap+MASS_TOL,
                 "Unmatched capacity replay transfer")
        result[name]={"total_l1":total,"shortfall_l1":max(0.,cap-total),"per_cycle_l1":masses,
                      "positive_cycles":sum(m>0 for m in masses),"reached_cap":abs(total-cap)<=MASS_TOL,
                      "distinct_events":len(b["actual_distinct_mass"]),"positive_by_cohort":b["positive_by_cohort"],
                      "reasons":dict(Counter(r["reason"] for r in receipts)),
                      "positive_borrows":sum(c["positive"] and c["capacity"]["borrowed"] for c in rows if "capacity" in c),
                      "terminal_debt":b["capacity_debt"]}
        if b.get("contact_audit"):
            contact=[c["contact_union"] for c in rows]
            result[name].update(lead_l1_by_cycle=[w["release"].get("lead",{}).get("lead_l1",0.) for w in b["cycles"]],
                last_contact_union=contact[-1] if contact else None,
                contact_union_l1_by_capture=[c["union"]["predicted_l1"] for c in contact],
                max_fraction_of_union_by_capture=[c["max_fraction_of_union"] for c in contact])
        allocation=[c["mass_receipt"]["allocation"] for c in rows if "allocation" in c.get("mass_receipt",{})]
        if allocation:
            result[name]["allocation"]={"fresh_partitioned_captures":len(allocation),
                "actual_post_l1":sum(r["actual_post_l1"] for r in allocation),
                "actual_support_l1":sum(r["actual_support_l1"] for r in allocation),
                "positive_support_captures":sum(r["actual_support_l1"]>0 for r in allocation)}
        if "mass_cap" in b:
            result[name]["mass_cap"]=cap
            result[name]["fresh_actual_l1"]=sum(c["transfer"]["applied_transfer_l1"]
                for c in rows if c["selected"]=="fresh")
            if b.get("specificity_ledger") is not None:
                result[name]["specificity_ledger"]=b["specificity_ledger"]
    baseline_name=next(iter(result))
    baseline=result[baseline_name]
    return {"by_branch":result,"comparisons":{name:{"mass_delta":r["total_l1"]-baseline["total_l1"],
        "equal_actual_mass":abs(r["total_l1"]-baseline["total_l1"])<=MASS_TOL,
        "both_reached_cap":r["reached_cap"] and baseline["reached_cap"],
        **({"same_nominal_cap":r["mass_cap"]==baseline["mass_cap"]} if "mass_cap" in r else {})}
        for name,r in result.items() if name!=baseline_name}}


def matched_specificity_comparison(branches):
    """Predeclared lower cap, actual mass match required at each physical endpoint."""
    strict=branches["matched_post_capacity"]
    specific=branches["matched_post_specificity"]
    _require(strict["start_sha256"]==specific["start_sha256"]
             and strict["mass_cap"]==specific["mass_cap"]==MATCHED_CAP,
             "Unmatched specificity comparison anchor/cap")
    rows=[]
    fresh_a=fresh_b=0.
    for a,b in zip(strict["cycles"],specific["cycles"],strict=True):
        _require(a["cycle"]==b["cycle"] and a["natural_cycle"] and b["natural_cycle"]
                 and a["ticks"]==b["ticks"],"Unmatched specificity physical endpoints")
        x,y=a["cumulative_actual_l1"],b["cumulative_actual_l1"]
        fresh_a+=sum(c["transfer"]["applied_transfer_l1"] for c in a["native_captures"] if c["selected"]=="fresh")
        fresh_b+=sum(c["transfer"]["applied_transfer_l1"] for c in b["native_captures"] if c["selected"]=="fresh")
        matched=min(x,y)>MASS_TOL and abs(x-y)<=MASS_TOL
        rows.append({"cycle":a["cycle"],"strict_actual_l1":x,"specific_actual_l1":y,
                     "strict_fresh_l1":fresh_a,"specific_fresh_l1":fresh_b,
                     "actual_mass_delta":y-x,"equal_positive_actual_mass":matched,
                     "equal_actual_fresh_mass":abs(fresh_a-fresh_b)<=MASS_TOL,
                     "specificity_vs_strict_at_equal_total_mass":retention_delta(a["recall"],b["recall"])
                         if matched and a["recall"] is not None and b["recall"] is not None else None})
    return {"predeclared_cap_l1":MATCHED_CAP,"mass_tolerance_l1":MASS_TOL,
            "cycles":rows,"final_equal_positive_actual_mass":bool(rows and rows[-1]["equal_positive_actual_mass"]),
            "final_quality_comparison":rows[-1]["specificity_vs_strict_at_equal_total_mass"] if rows else None}


def run_residual_learning(core,pairs,keys,baseline,*,measure,check_time,max_ticks,
                          cycles=6,retention_ticks=8,wave62=False,wave63=False,wave63b=False,wave64=False,wave65=False,wave66=False,wave67=False,wave68=False,wave69=False,wave70=False,wave71=False,wave72=False,wave73=False,wave74=False,wave75=False,wave76=False,wave77=False):
    from ziwago.organism.native_slot_bundle import export_native_bundle
    _require(len(pairs)==len(keys)>=4 and len(set(keys))==len(keys)
             and type(cycles) is int and 2<=cycles<=8 and type(retention_ticks) is int and 1<=retention_ticks<=4096
             and type(max_ticks) is int and max_ticks>0 and all(type(b) is bool for b in (wave62,wave63,wave63b,wave64,wave65,wave66,wave67,wave68,wave69,wave70,wave71,wave72,wave73,wave74,wave75,wave76,wave77)) and sum((wave62,wave63,wave63b,wave64,wave65,wave66,wave67,wave68,wave69,wave70,wave71,wave72,wave73,wave74,wave75,wave76,wave77))<=1
             and (not (wave66 or wave67 or wave68 or wave69 or wave70 or wave71 or wave72 or wave73 or wave74 or wave75 or wave76 or wave77) or (cycles,retention_ticks)==(6,8)),"Invalid residual learning schedule")
    wave76 = wave76 or wave77
    wave75 = wave75 or wave76
    wave74 = wave74 or wave75
    wave73 = wave73 or wave74
    wave72 = wave72 or wave73  # identical replay/teacher protocol, new delayed local clock only
    teacher_arms=CODEC_ARMS if wave63b else AGREEMENT_ARMS if (wave62 or wave63 or wave64 or wave65 or wave66 or wave67 or wave68 or wave69 or wave70 or wave71 or wave72) else ARMS
    capacity_arms=COVERAGE_CAPACITY if wave72 else CONCENTRATION_CAPACITY if wave70 or wave71 else READOUT_CAPACITY if wave66 or wave67 or wave68 or wave69 or wave70 or wave71 or wave72 else SPECIFICITY_CAPACITY if wave65 else ALLOCATION_CAPACITY if wave64 else CONTACT_CAPACITY if (wave63 or wave63b) else LEAD_CAPACITY if wave62 else CAPACITY
    lead_audit=wave62 or wave63 or wave63b or wave64 or wave65 or wave66 or wave67 or wave68 or wave69 or wave70 or wave71 or wave72
    contact_audit=wave63 or wave63b or wave64 or wave65 or wave66 or wave67 or wave68 or wave69 or wave70 or wave71 or wave72
    acquisition_contacts={} if contact_audit else None
    plan=TransitionPlan(dict(zip(keys,(p.response_ids for p in pairs),strict=True)),core.eos_token_id)
    bank=ResidualBank(core)
    learned=export_native_bundle(core)["export_sha256"]
    spent=0
    def remaining():
        check_time()
        _require(spent<max_ticks,"Wave61 physical budget exhausted")
        return max_ticks-spent
    def annotate(panel):
        return annotate_competition(annotate_closure(evaluated_panel(panel,plan)),plan)
    def observe(arm="residual_observe",*,token_cues_off=False,drive_journal=None,threshold_mode=None,cue_plan=None):
        return annotate(measure("role_address_theta",probe_arm=arm,residual_bank=bank,
                                **({"token_cues_off":token_cues_off} if wave66 else {}),
                                **({"drive_journal":drive_journal} if wave67 or wave68 or wave69 or wave70 or wave71 or wave72 else {}),
                                **({"threshold_mode":threshold_mode} if wave69 or wave70 or wave71 or wave72 else {}),
                                **({"cue_plan":cue_plan} if wave74 else {})))
    def comparison(passive=None):
        panels={a:(passive if a==ARMS[0] and passive is not None else observe(a)) for a in ARMS}
        return {"panels":panels,"summary":residual_comparison(panels,seal_tick)}
    def snapshot():
        return _queue_snapshot(core,"wave57_presentation_id")
    annotate(baseline)
    with _branch(core) as start:
        controller=ClosureCredit(plan,"closure_contrast")
        first_tick=int(core.chemistry.tick)
        _require(all(pid is None for _,pid in snapshot()),"Wave61 source already has current cohort")
        acquired=[]
        for epoch in range(2):
            for key,pair in zip(keys,pairs,strict=True):
                row=native_sequence_lesson(core,pair,key,epoch,full_sequence=True,
                    physiology="calcium_feedback",max_ticks=remaining(),transition_controller=controller,
                    presentation_namespace="wave57",residual_bank=bank,contact_evidence=acquisition_contacts)
                spent+=row["ticks"]; acquired.append(row)
        seal_tick=int(core.chemistry.tick)
        sealed=bank.seal()
        common=observe()
        arms={}; capacity={}
        def wait_branch(name,fresh,specificity,trained,contact_evidence=None,*,delay=False):
            nonlocal spent
            with _branch(core) as wait_start:
                cfg=core.life.cfg
                cfg.replay_qualification_enabled=cfg.replay_audit_enabled=True
                _require(not (cfg.replay_balanced_enabled or cfg.replay_resilience_enabled or cfg.replay_homeostasis_enabled),
                         "Conflicting Wave61 replay policy")
                paced=name!="awake_hold"
                mass_cap=MATCHED_CAP if wave65 and name.startswith("matched_") else MASS_CAP
                policy={"paced_capacity_strict":"strict","paced_capacity_borrow":"borrow"}.get(name)
                lead={"paced_fixed_lead":"fixed_lead","paced_adaptive_lead":"adaptive_lead"}.get(name)
                contact_policy=None
                journal=None
                if (wave67 or wave68 or wave69 or wave70 or wave71 or wave72) and name in ("paced_post_specificity","paced_post_leverage","paced_post_coverage"):
                    from ziwago.scco.compartment_journal import CompartmentReplayJournal
                    journal=CompartmentReplayJournal(core,track_presentations=wave76 and name=="paced_post_coverage")
                elif wave66 and name=="paced_post_specificity":
                    from ziwago.scco.replay_write_journal import ReplayWriteJournal
                    journal=ReplayWriteJournal(core)
                if contact_audit and paced:
                    from ziwago.scco.contact_specialization import ContactPolicy
                    lead="adaptive_lead"
                    contact_policy=ContactPolicy(core,fresh,contact_evidence,{
                        "paced_adaptive_lead":"observe","paced_post_strict":"strict","paced_post_fallback":"fallback",
                        "paced_post_capacity":"capacity_post","paced_post_adaptive":"adaptive_post",
                        "paced_post_specificity":"specificity_post","matched_post_capacity":"capacity_post",
                        "matched_post_specificity":"specificity_post","paced_post_leverage":"specificity_post","paced_post_coverage":"specificity_post"}[name],
                        concentrate_post=(wave70 or wave71 or wave72) and name in ("paced_post_leverage","paced_post_coverage"),
                        preserve_post_rows=wave72 and name=="paced_post_coverage")
                with fresh_replay_scope(core,PERSISTENT_MODE if paced else "fresh_balanced",fresh,
                    namespace="wave57",specificity=specificity,wave58=True,mass_cap=mass_cap if paced else None,
                    pace_cycles=cycles if paced else None,pace_cycle_ticks=retention_ticks if paced else None,
                    capacity_mode=policy,lead_mode=lead,contact_audit=lead_audit and paced,contact_policy=contact_policy,write_journal=journal) as scope:
                    waits=[]
                    for cycle in range(1,cycles+1):
                        if not core.chemistry.is_awake: break
                        _require(remaining()>=retention_ticks,"Wave61 retention ticks exhausted")
                        release=scope.begin_cycle(cycle) if paced else None
                        before=snapshot()
                        a,b,c=len(scope.captures),len(scope.scans),len(scope.energy)
                        row=_retention_wait(core,sleep=paced,ticks=retention_ticks,check_time=check_time)
                        spent+=retention_ticks
                        captures=scope.captures[a:]
                        delta=_queue_delta(before,snapshot(),row["replay_attempts"])
                        _require(len(captures)==row["replay_attempts"] and delta["removal_reconciled_with_attempts"]
                            and sorted(r["presentation_id"] for r in captures if r["selected"]=="fresh")
                            ==delta["new_presentation_ids_removed"],"Unreconciled Wave61 replay")
                        if paced:
                            if lead_audit:
                                release=dict(scope.cycle_receipts[-1])
                            _require(scope.applied_mass<=release["released_cap"]+MASS_TOL,
                                     "Exceeded physical cycle allowance")
                            if lead_audit:
                                base=released_mass(mass_cap,cycle,cycles)
                                limit=0. if cycle==cycles else .5*mass_cap/cycles
                                _require(base<=release["released_cap"]<=base+limit+MASS_TOL,
                                         "Exceeded bounded future release")
                        if (wave67 or wave68 or wave69 or wave70 or wave71 or wave72) and journal is not None:
                            from tools.probes.compartment_readout import ENDPOINTS as COUPLED_ENDPOINTS
                            active_journal=journal if (cycle in COUPLED_ENDPOINTS if wave67 else cycle==cycles) else None
                        else:
                            active_journal=None
                        recall=observe(drive_journal=active_journal) if row["end_phase"]=="awake" else None
                        readout=None; coupled=None
                        if wave66 and journal is not None:
                            from tools.probes.replay_readout import ENDPOINTS,diagnose_endpoint
                            if cycle in ENDPOINTS:
                                _require(recall is not None,"Wave66 endpoint not awake")
                                readout=diagnose_endpoint(core,journal,recall,observe=observe,
                                    cycle=cycle,applied_mass=scope.applied_mass,check_time=check_time)
                        if wave67 and active_journal is not None:
                            from tools.probes.compartment_readout import diagnose_compartments
                            _require(recall is not None,"Wave67 endpoint not awake")
                            coupled=diagnose_compartments(core,journal,recall,observe=observe,
                                endpoint=cycle,applied_mass=scope.applied_mass,check_time=check_time)
                        waits.append({**row,"cycle":cycle,"release":release,"queue_provenance":delta,
                            "native_captures":captures,"native_scans":scope.scans[b:],"energy":scope.energy[c:],
                            "cumulative_actual_l1":scope.applied_mass,"recall":recall,
                            "delta_from_trained":retention_delta(trained,recall) if recall else None,
                            **({"readout_coupling":readout} if readout is not None else {}),
                            **({"compartment_readout":coupled} if coupled is not None else {})})
                    final=comparison(waits[-1]["recall"]) if not paced and waits and waits[-1]["recall"] else None
                    branch_result={"start_sha256":wait_start,"cycles":waits,"final_residual":final,
                        "applied_transfer_l1":sum(c["transfer"]["applied_transfer_l1"] for c in scope.captures),
                        "actual_distinct_mass":dict(scope.distinct_mass),"positive_by_cohort":dict(scope.positives),
                        "capacity_debt":scope.capacity_debt,"capacity_mode":policy,
                        **({"mass_cap":mass_cap,
                            "specificity_ledger":{"actual_post_l1":scope.fresh_post_mass,
                                "actual_support_l1":scope.fresh_support_mass,
                                "support_fraction":scope.fresh_support_mass/(scope.fresh_post_mass+scope.fresh_support_mass)
                                    if scope.fresh_post_mass+scope.fresh_support_mass else 0.}
                                if contact_policy.mode=="specificity_post" else None}
                           if (wave65 or wave66 or wave67 or wave68 or wave69 or wave70 or wave71 or wave72) and paced else {}),
                        **({"write_journal":{"writes":list(journal.writes),"endpoint":journal.endpoint()}}
                           if journal is not None else {}),
                        **({"compartment_writes":list(journal.pair_writes)} if (wave67 or wave68 or wave69 or wave70 or wave71 or wave72) and journal is not None else {}),
                        **({"lead_mode":lead,"contact_audit":lead_audit and paced} if lead_audit else {}),**scope.specificity.summary()}
                if delay and (wave68 or wave69 or wave70 or wave71 or wave72):
                    from tools.probes.autonomous_aging import DELAY_TICKS,retention_factorial
                    origin_match=(wave71 and name=="paced_post_leverage") or (wave72 and not wave73 and name=="paced_post_coverage")
                    clearance=wave73 and name=="paced_post_coverage"
                    cost=(4 if journal is not None else 2)*DELAY_TICKS
                    _require(len(waits)==cycles and waits[-1]["recall"] is not None and remaining()>=cost+(4*DELAY_TICKS if origin_match else 2*DELAY_TICKS if clearance else 0),
                             "Wave68 factorial requires complete matched endpoint and budget")
                    branch_result["aging_factorial"]=retention_factorial(core,journal=journal,intact=waits[-1]["recall"],
                        observe=observe,applied_mass=branch_result["applied_transfer_l1"],check_time=check_time,threshold_gain=wave69,threshold_observe=wave70 or wave71 or wave72,origin_match=origin_match,selective_clearance=clearance,cue_excitability=wave74 and clearance,dendritic_cue=wave75 and clearance,origin_cue=wave76 and clearance,transport_origin=wave77 and clearance)
                    spent+=cost+(branch_result["aging_factorial"]["origin_probe"]["physical_ticks"] if origin_match else
                                 branch_result["aging_factorial"]["clearance_probe"]["physical_ticks"] if clearance else 0)
                elif delay:
                    from tools.probes.compartment_readout import DELAY_TICKS,delayed_readout
                    _require(wave67 and len(waits)==cycles and waits[-1]["recall"] is not None
                             and remaining()>=DELAY_TICKS,"Wave67 delay requires matched complete endpoint and budget")
                    branch_result["delayed"]=delayed_readout(core,journal=journal,intact=waits[-1]["recall"],
                        observe=observe,applied_mass=branch_result["applied_transfer_l1"],check_time=check_time)
                    spent+=DELAY_TICKS
                return branch_result
        for arm in teacher_arms:
            with _branch(core) as train_start:
                ctl=deepcopy(controller)
                lessons=[]
                contacts=dict(acquisition_contacts) if contact_audit and arm==ARMS[0] else None
                for key,pair in zip(keys,pairs,strict=True):
                    gated=arm in ("residual_stored_agreement","residual_stored_codec")
                    session=ResidualLearningSession(core,bank,"residual_stored" if gated else arm,agreement_gate=gated,
                        codec_mode=("qualified" if arm=="residual_stored_codec" else "audit") if wave63b else None)
                    row=native_sequence_lesson(core,pair,key,2,full_sequence=True,
                        physiology="calcium_feedback",max_ticks=remaining(),transition_controller=ctl,
                        presentation_namespace="wave57",residual_training=session,contact_evidence=contacts)
                    spent+=row["ticks"]; lessons.append(row)
                trained_tick=int(core.chemistry.tick)
                fresh=pin_fresh(core.life.replay,first_tick=first_tick,final_tick=trained_tick,namespace="wave57")
                admitted={p["receipt"]["wave57_presentation_id"]:p["receipt"]
                    for l in [*acquired,*lessons] for p in l["positions"] if p["replay_admitted"]}
                specificity=pin_closure(core.life.replay,fresh,admitted)
                trained=comparison(); passive=trained["panels"][ARMS[0]]
                awake=wait_branch("awake_hold",fresh,specificity,passive,delay=(wave67 or wave68 or wave69 or wave70 or wave71 or wave72) and arm==ARMS[0])
                if arm==ARMS[0]:
                    for name in capacity_arms:
                        delay_names=("paced_post_leverage","paced_post_coverage") if wave72 else ("paced_post_specificity","paced_post_leverage")
                        capacity[name]=wait_branch(name,fresh,specificity,passive,contacts,delay=(wave67 or wave68 or wave69 or wave70 or wave71 or wave72) and name in delay_names)
                    _require(len({r["start_sha256"] for r in [awake,*capacity.values()]})==1,
                             "Unmatched capacity replay source")
                arms[arm]={"start_sha256":train_start,"trained_tick":trained_tick,"lessons":lessons,
                    "training_ticks":sum(l["ticks"] for l in lessons),"training":training_summary(lessons),
                    "transition_credit":transition_summary(lessons,"wave57"),"boundary_credit":boundary_summary(lessons),
                    "trained":trained,"delta_from_common":retention_delta(common,passive),"awake_hold":awake}
                if lead_audit:
                    receipts=[p["wave61_residual_learning"]["residual"] for l in lessons for p in l["positions"]]
                    arms[arm]["residual_dose"]={"alpha_sum":sum(r["alpha"] for r in receipts),
                        "alpha_unqualified_sum":sum(r.get("alpha_unqualified") or 0. for r in receipts),
                        "agreement_abstentions":sum(r["status"]=="agreement_abstain" for r in receipts),
                        "gated":gated}
                    if wave63b:
                        arms[arm]["codec_summary"]={
                            "applied_distinct":sum(r["status"]=="applied" and r["codec"]["selected"]["distinct"] for r in receipts),
                            "applied_code_null":sum(r["status"]=="applied" and not r["codec"]["selected"]["distinct"] for r in receipts),
                            "codec_abstentions":sum(r["status"]=="codec_abstain" for r in receipts),
                            "fraction_counts":dict(Counter(str(r["codec"]["fraction"]) for r in receipts if r["status"]=="applied"))}
        _require(len({r["start_sha256"] for r in arms.values()})==1 and bank.summary()==sealed,
                 "Unmatched teacher anchor or mutated sealed bank")
        result={"start_sha256":start,"bank":sealed,"seal_tick":seal_tick,"acquisition_lessons":acquired,
                "acquisition_ticks":sum(l["ticks"] for l in acquired),"common_recall":common,"learning_arms":arms,
                "teacher_comparison":teacher_comparison(arms),"capacity_branches":capacity,
                "capacity":capacity_summary(capacity)}
        if wave65:
            result["matched_mass_comparison"]=matched_specificity_comparison(capacity)
        if wave67:
            from tools.probes.compartment_readout import matched_delay
            result["matched_delay"]=matched_delay(arms[ARMS[0]]["awake_hold"],capacity["paced_post_specificity"])
        if wave68 or wave69 or wave70 or wave71 or wave72:
            from tools.probes.autonomous_aging import matched_aging
            result["matched_aging"]=matched_aging(arms[ARMS[0]]["awake_hold"],capacity["paced_post_coverage" if wave72 else "paced_post_specificity"])
        if wave70 or wave71:
            from tools.probes.replay_concentration import concentration_comparison
            result["concentration_comparison"]=concentration_comparison(capacity)
        if wave72:
            from tools.probes.coverage_concentration import coverage_comparison
            result["coverage_comparison"]=coverage_comparison(capacity)
    _require(start==learned and export_native_bundle(core)["export_sha256"]==learned,"Wave61 learned source changed")
    waits=[(name,b) for name,b in capacity.items()]+[("awake_hold",a["awake_hold"]) for a in arms.values()]
    return {"protocol":("native_clock_transported_origin" if wave77 else "native_origin_cue_competition" if wave76 else "native_dendritic_cue_allocation" if wave75 else "native_replay_cue_excitability" if wave74 else
                        "native_replay_selective_fast_clearance" if wave73 else
                        "native_post_row_coverage_consolidation" if wave72 else
                        "native_origin_resolved_paired_retention" if wave71 else
                        "native_mass_constrained_contact_leverage" if wave70 else
                        "native_threshold_resolved_afferent_recall" if wave69 else
                        "native_autonomous_ff_retention_aging" if wave68 else
                        "native_compartment_coupled_replay_readout" if wave67 else
                        "native_replay_readout_causal_localization" if wave66 else
                        "native_post_priority_specificity_consolidation" if wave65 else
                        "native_capacity_aware_contact_allocation" if wave64 else
                        "native_codec_qualified_credit_contact_specialization" if wave63b else
                        "native_contact_specialization_codec_kernel_only" if wave63 else
                        "native_contact_budget_agreement_gated_credit" if wave62 else
                        "native_capacity_replay_residual_eligibility_learning"),"source_restored":True,
            "release_permitted":False,**({"compartment_readout":"paired_endpoint_certified_slow_fast_effective_drive_and_delay"} if wave67 else {}),**({"readout_coupling":"endpoint_certified_slow_undo_and_token_cue_ablation"} if wave66 else {}),
            **({"contact_allocation":"post_priority_actual_fresh_fraction"} if wave65 or wave66 or wave67 or wave68 or wave69 or wave70 or wave71 or wave72 else
                                       {"contact_allocation":"native_post_first_disjoint_partitions"} if wave64 else {}),**({"codec_integration":"native_flat_same_history"} if wave63b else {"codec_integration":"kernel_only_not_connected_to_flat"} if wave63 else {}),"total_physical_ticks":spent,"initial_learned_sha256":learned,
            "matched_retention_cycles":all(len(b["cycles"])==cycles and all(
                w["awake_control_valid"] if name=="awake_hold" else w["natural_cycle"] for w in b["cycles"])
                for name,b in waits),"experiment":result}
