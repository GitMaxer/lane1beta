"""Wave55: opt-in cohort-aware ordering, not fabricated replay or priority writes.

Freshness is a pinned presentation cohort from a real queue and a physical
admission clock. Cue overlap is not proof of episode-specific transfer.
"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import math
from .episodic_replay import EPISODIC_MODE, PERSISTENT_MODE

_SCOPE = ContextVar("native_fresh_replay", default=None)
MODES = ("qualified_priority", "fresh_balanced")
SPECIFIC_MODE = "fresh_specific"
CLOSURE_MODE = "fresh_closure"
NAMESPACES = ("wave55","wave56","wave57")


def identity(record, namespace="wave55"):
    if namespace not in NAMESPACES:
        raise ValueError("Invalid fresh presentation namespace")
    receipt = record.get("learning_receipt") or {}
    return receipt.get(f"{namespace}_presentation_id"), receipt.get(f"{namespace}_admitted_tick")


def pin_fresh(queue, *, first_tick, final_tick, namespace="wave55"):
    if (type(first_tick) is not int or type(final_tick) is not int
            or not 0 <= first_tick < final_tick or namespace not in NAMESPACES):
        raise ValueError("Invalid fresh replay cohort clock")
    fresh = {}
    for row in queue:
        pid, tick = identity(row,namespace)
        if pid is None and tick is None:
            continue
        if (not isinstance(pid,str) or not pid.startswith(namespace+"/") or pid in fresh
                or type(tick) is not int or not first_tick < tick <= final_tick
                or row["learning_receipt"].get("loss_status") != "scored"):
            raise ValueError("Invalid fresh presentation provenance")
        fresh[pid] = tick
    return fresh


def cohort_order(queue, fresh, positives, mode, namespace="wave55"):
    if mode not in MODES or namespace not in NAMESPACES:
        raise ValueError("Invalid cohort ordering mode")
    cohorts = []
    for row in queue:
        pid, tick = identity(row,namespace)
        if pid is None and tick is None:
            cohorts.append("carried")
        elif pid in fresh and fresh[pid] == tick:
            cohorts.append("fresh")
        else:
            raise ValueError("Unpinned replay presentation")
    preferred = ("fresh" if positives.get("fresh",0) <= positives.get("carried",0) else "carried")
    order = sorted(range(len(queue)), key=lambda i: (
        int(mode == "fresh_balanced" and cohorts[i] == preferred), queue[i]["priority"]), reverse=True)
    return order, cohorts, preferred


def energy_release(atp, ado, floor):
    if (not atp or len(atp) != len(ado) or
            any(type(x) not in (int,float) or not math.isfinite(x) or not 0 <= x <= 1
                for x in (*atp,*ado,floor))):
        raise ValueError("Invalid zonal energy evidence")
    release = min(e/(1+(a/.35)**2) for e,a in zip(atp,ado))
    return release, release > floor


class FreshReplay:
    def __init__(self, core, mode, fresh, namespace="wave55", specificity=None, *, wave58=False, mass_cap=None, pace_cycles=None, pace_cycle_ticks=None, event_mass_fair=False, capacity_mode=None, lead_mode=None, contact_audit=False,contact_policy=None,write_journal=None):
        if (mode not in (*MODES,SPECIFIC_MODE,CLOSURE_MODE,EPISODIC_MODE,PERSISTENT_MODE) or namespace not in NAMESPACES
                or (namespace in ("wave56","wave57")) != (specificity is not None)
                or mode==SPECIFIC_MODE and namespace not in ("wave56","wave57")
                or mode==CLOSURE_MODE and namespace!="wave57"
                or type(wave58) is not bool or wave58 and namespace!="wave57"
                or mode in (EPISODIC_MODE,PERSISTENT_MODE) and not wave58):
            raise ValueError("Invalid fresh replay mode or specificity")
        self.core, self.mode, self.fresh = core, mode, dict(fresh)
        self.namespace = namespace
        self.wave58 = wave58
        if mass_cap is not None and (not wave58 or type(mass_cap) not in (int,float)
                                     or not math.isfinite(mass_cap) or mass_cap<=0):
            raise ValueError("Invalid scoped replay mass cap")
        if (type(event_mass_fair) is not bool
                or pace_cycles is not None and (mass_cap is None or type(pace_cycles) is not int
                                               or not 1<=pace_cycles<=64)
                or (pace_cycles is None)!=(pace_cycle_ticks is None)
                or pace_cycle_ticks is not None and (type(pace_cycle_ticks) is not int or pace_cycle_ticks<1)
                or event_mass_fair and (pace_cycles is None or mode!=PERSISTENT_MODE)):
            raise ValueError("Invalid budget-paced replay policy")
        from .replay_capacity import MODES as CAPACITY_MODES
        if capacity_mode is not None and (capacity_mode not in CAPACITY_MODES or pace_cycles is None
                                          or mode!=PERSISTENT_MODE or event_mass_fair):
            raise ValueError("Invalid capacity-aware replay policy")
        from .replay_budget import MODES as LEAD_MODES
        if (type(contact_audit) is not bool or (lead_mode is not None or contact_audit) and (
                pace_cycles is None or mode!=PERSISTENT_MODE or capacity_mode is not None or event_mass_fair)
                or lead_mode is not None and lead_mode not in LEAD_MODES):
            raise ValueError("Invalid replay budget lead policy")
        if contact_policy is not None and (contact_policy.core is not core or contact_policy.fresh!=dict(fresh)
                or not contact_audit or lead_mode!="adaptive_lead"):
            raise ValueError("Contact specialization requires matched adaptive replay")
        self.contact_policy=contact_policy
        if write_journal is not None:
            from .replay_write_journal import ReplayWriteJournal
            if (not isinstance(write_journal,ReplayWriteJournal) or write_journal.core is not core
                    or write_journal.writes or write_journal.active or contact_policy is None
                    or contact_policy.mode!="specificity_post" or mode!=PERSISTENT_MODE):
                raise ValueError("Wave66 requires an empty owner-bound native specificity journal")
        self.write_journal=write_journal
        self.selected_masks={}
        self.allocation_actual=[]
        self.concentrated_masks={}
        self.allocation_seen=set()
        self.fresh_post_mass=0.
        self.fresh_support_mass=0.
        self.lead_mode=lead_mode
        self.contact_audit=contact_audit
        self._lead_decided=False
        self.capacity_mode=capacity_mode
        self.capacity_debt=0
        self.pace_cycles=pace_cycles
        self.pace_cycle_ticks=pace_cycle_ticks
        self.event_mass_fair=event_mass_fair
        self.cycle=0
        self.released_cap=mass_cap if pace_cycles is None else 0.
        self.distinct_mass=Counter()
        self.cycle_receipts=[]
        self.mass_cap = mass_cap
        self.applied_mass = 0.
        self.mass_plan = None
        self.reserve_receipts = []
        self.specificity = None
        if specificity is not None:
            from .replay_specificity import ReplaySpecificity
            if set(specificity) != set(fresh):
                raise ValueError("Incomplete fresh specificity")
            if wave58:
                from .episodic_replay import EpisodicSpecificity
                self.specificity = EpisodicSpecificity(specificity)
            elif namespace=="wave57":
                from .closure_specificity import ClosureSpecificity
                self.specificity = ClosureSpecificity(specificity)
            else:
                self.specificity = ReplaySpecificity(specificity)
        self.positives = Counter()
        self.scans, self.captures, self.energy = [], [], []
        self.pending = None

    def begin_cycle(self,cycle):
        """External experiment boundary, at natural awake state only."""
        from .replay_pacing import released_mass
        if (self.pace_cycles is None or cycle!=self.cycle+1 or self.pending is not None
                or not self.core.chemistry.is_awake or getattr(self.core,"_evaluation_depth",0)):
            raise RuntimeError("Invalid paced replay cycle boundary")
        if self.cycle_receipts and int(self.core.chemistry.tick)-self.cycle_receipts[-1]["tick"]!=self.pace_cycle_ticks:
            raise RuntimeError("Paced allowance cannot be released before its physical cycle")
        released=released_mass(self.mass_cap,cycle,self.pace_cycles)
        lead=None
        if self.lead_mode is not None:
            from .replay_budget import release_with_lead
            lead=release_with_lead(self.mass_cap,cycle,self.pace_cycles,mode=self.lead_mode,applied=self.applied_mass)
            released=lead["released_cap"]
        self._lead_decided=self.lead_mode!="adaptive_lead" or cycle==self.pace_cycles
        if released<self.released_cap:
            raise RuntimeError("Replay release cannot move backwards")
        self.cycle=cycle
        self.cycle_receipts.append({"cycle":cycle,"tick":int(self.core.chemistry.tick),
                                    "release_before":self.released_cap,"released_cap":released,
                                    "applied_before":self.applied_mass,
                                    "carried_allowance":max(0.,self.released_cap-self.applied_mass)})
        if lead is not None:
            self.cycle_receipts[-1]["lead"]=lead
            self.cycle_receipts[-1]["initial_released_cap"]=released
        self.released_cap=released
        return dict(self.cycle_receipts[-1])

    def admit(self, chem):
        release, permitted = energy_release(chem.zone_atp.detach().cpu().tolist(),
            chem.zone_ado.detach().cpu().tolist(), float(chem.cfg.theta_energy))
        self.energy.append({"tick": int(chem.tick), "release_min": release,
                            "floor": float(chem.cfg.theta_energy), "permitted": permitted})
        if self.mass_cap is not None:
            from .replay_mass import MASS_TOL
            if self.pace_cycles is not None and self.cycle==0:
                raise RuntimeError("Paced replay has no released cycle")
            mass_permitted = self.released_cap-self.applied_mass>MASS_TOL
            self.energy[-1]["mass_permitted"] = mass_permitted
            if self.pace_cycles is not None:
                self.energy[-1].update(cycle=self.cycle,released_cap=self.released_cap,
                                       applied_mass=self.applied_mass)
            if permitted and mass_permitted and (self.capacity_mode is not None or
                    self.contact_policy is not None and self.contact_policy.support_share is not None):
                from .replay_capacity import nominal_slots
                if chem.phase!="nrem":
                    raise RuntimeError("Capacity clock requires native NREM")
                clock={"elapsed_ms":float(chem.phase_elapsed_ms),
                       "min_ms":float(chem.physiology_cfg.nrem_min_ms),
                       "interval_ms":float(self.core.life.cfg.replay_interval_ms),
                       "cycle_ticks_left":self.cycle_receipts[-1]["tick"]+self.pace_cycle_ticks-int(chem.tick)}
                self.energy[-1]["capacity_clock"]={**clock,"estimated_slots":nominal_slots(**clock)}
            return permitted and mass_permitted
        return permitted

    def opportunities(self, columns, queue, factor, cohorts=None):
        """Read-only pre-scan or explicit boundary probe; no clock changes."""
        if not self.wave58:
            raise RuntimeError("Opportunity profile requires Wave58")
        from .replay_qualification import opportunity_profile
        if cohorts is None:
            _,cohorts,_=cohort_order(queue,self.fresh,self.positives,"fresh_balanced",self.namespace)
        profiles=opportunity_profile(columns,queue,factor)
        out=[]
        for record,cohort,profile in zip(queue,cohorts,profiles,strict=True):
            meta=self.specificity.row(record) if cohort=="fresh" else None
            out.append({**profile,"cohort":cohort,
                    "presentation_id":identity(record,self.namespace)[0],
                    "event_id":meta["event_id"] if meta else None,
                    "lane":meta["lane"] if meta else None})
        return out

    def select(self, columns, queue, factor, tick):
        from .replay_qualification import _select_capture_ordered
        if self.pending is not None:
            raise RuntimeError("Unconsumed replay candidate")
        mode = "fresh_balanced" if self.mode in (SPECIFIC_MODE,CLOSURE_MODE,EPISODIC_MODE,PERSISTENT_MODE) else self.mode
        order, cohorts, preferred = cohort_order(queue,self.fresh,self.positives,mode,self.namespace)
        if self.mode==SPECIFIC_MODE:
            order = self.specificity.order(queue,order,cohorts)
        elif self.mode==CLOSURE_MODE:
            order = self.specificity.closure_order(queue,order,cohorts)
        elif self.mode in (EPISODIC_MODE,PERSISTENT_MODE):
            order = self.specificity.episodic_order(queue,order,cohorts)
        opportunity = self.opportunities(columns,queue,factor,cohorts) if self.wave58 else None
        if self.event_mass_fair:
            from .replay_pacing import event_mass_order
            order=event_mass_order(order,opportunity,self.distinct_mass)
        capacity=None
        if self.capacity_mode is not None:
            from .replay_capacity import capacity_order
            admission=self.energy[-1]
            if admission["tick"]!=tick or "capacity_clock" not in admission:
                raise RuntimeError("Capacity selection lacks physical admission")
            order,capacity=capacity_order(order,opportunity,self.positives,self.specificity.distinct_by_event,
                remaining=max(0.,self.released_cap-self.applied_mass),
                slots=admission["capacity_clock"]["estimated_slots"],mode=self.capacity_mode,debt=self.capacity_debt)
        full_opportunity=opportunity
        specialization=None
        if self.contact_policy is not None:
            opportunity,masks,specialization=self.contact_policy.scan(columns,queue,factor,full_opportunity)
        allocation_rank=None
        allocation_rows=None
        if self.contact_policy is not None and self.contact_policy.support_share is not None:
            from .contact_allocation import rank_capacity
            from .specificity_consolidation import MODE as SPECIFICITY_MODE, rank_post_priority
            from .replay_budget import LEAD_FRACTION
            admission=self.energy[-1]
            if admission["tick"]!=tick or "capacity_clock" not in admission:
                raise RuntimeError("Contact allocation lacks physical NREM clock")
            remaining=max(0.,self.released_cap-self.applied_mass)
            headroom=0. if self._lead_decided else LEAD_FRACTION*self.mass_cap/self.pace_cycles
            ranking_args=dict(allowance=remaining+headroom,
                slots=admission["capacity_clock"]["estimated_slots"],positives=self.positives,
                distinct_counts=self.specificity.distinct_by_event)
            if self.contact_policy.mode==SPECIFICITY_MODE:
                order,allocation_rank,allocation_rows=rank_post_priority(order,full_opportunity,
                    specialization["candidate_post_l1"],**ranking_args)
            else:
                order,allocation_rank,allocation_rows=rank_capacity(order,full_opportunity,
                    specialization["candidate_post_l1"],**ranking_args,share=self.contact_policy.support_share)
            allocation_rank.update(current_remaining_l1=remaining,possible_lead_l1=headroom)
        if self.contact_policy is None or self.contact_policy.mode=="observe":
            index, stats = _select_capture_ordered(columns,queue,factor,order)
        else:
            ranking=allocation_rows if allocation_rows is not None else opportunity
            index=next((i for i in order if ranking[i]["status"]=="positive"),None)
            checked=len(order) if index is None else order.index(index)+1
            # The dense physical profiles were already evaluated across the queue.
            cids={item["id"] for r in queue for item in r["columns"]}
            stats={"records_checked":checked,"synapse_checks":len(cids),
                   "dense_cells":sum(columns[cid].w_ff.mask.numel() for cid in cids),
                   "cue_checks":sum(len(r["columns"]) for r in queue),
                   "predicted_l1":ranking[index]["predicted_l1"] if index is not None else 0.}
        if allocation_rank is not None:
            if index!=allocation_rank["selected_index"]:
                raise RuntimeError("Capacity-aware contact selection disagrees with preview")
            specialization["allocation_ranking"]=allocation_rank
        if specialization is not None:
            self.selected_masks=({id(columns[cid].w_ff):mask for cid,mask in masks[index].items()}
                                 if index is not None else {})
            specialization["selected_policy"]=specialization["policies"][index] if index is not None else None
        lead_decision=None
        if self.lead_mode=="adaptive_lead" and not self._lead_decided:
            from .replay_budget import release_with_lead
            admission=self.energy[-1]
            if (admission["tick"]!=tick or not admission["permitted"] or not admission["mass_permitted"]
                    or self.core.chemistry.phase!="nrem"):
                raise RuntimeError("Lead selection lacks physical NREM admission")
            lead_decision=release_with_lead(self.mass_cap,self.cycle,self.pace_cycles,
                mode=self.lead_mode,applied=self.applied_mass,selected_preview=stats["predicted_l1"])
            self.released_cap=lead_decision["released_cap"]
            self.cycle_receipts[-1].update(released_cap=self.released_cap,lead=lead_decision,decision_tick=int(tick))
            admission.update(released_cap=self.released_cap,pace_lead=lead_decision)
            self._lead_decided=True
        if capacity is not None and index!=capacity["selected_index"]:
            raise RuntimeError("Capacity prediction disagrees with native selection")
        row = {"tick": int(tick), "preferred": preferred if mode == "fresh_balanced" else None,
               "available": dict(Counter(cohorts)), "prior_positive": dict(self.positives),
               "selected": cohorts[index] if index is not None else None, **stats}
        if capacity is not None:
            row["capacity"]=capacity
        if self.contact_audit:
            from .replay_budget import contact_union_profile
            row["contact_union"]=contact_union_profile(columns,queue,factor,full_opportunity)
        if specialization is not None:
            row["contact_specialization"]=specialization
        if lead_decision is not None:
            row["pace_lead"]=lead_decision
        if opportunity is not None:
            row["opportunity"]=opportunity
            if self.pace_cycles is not None:
                row.update(cycle=self.cycle,prior_distinct_mass=dict(self.distinct_mass),
                           event_mass_fair=self.event_mass_fair)
            row["tag_reserve"]=0.
            if index is not None:
                if opportunity[index]["status"]!="positive":
                    raise RuntimeError("Wave58 opportunity disagrees with native capture preview")
                if self.mode==PERSISTENT_MODE:
                    eligible={r["event_id"] for i,r in enumerate(opportunity) if i!=index
                              and r["cohort"]=="fresh" and r["lane"]=="distinct" and r["status"]=="positive"}
                    row["tag_reserve"]=self.specificity.reserve(cohorts[index],self.specificity.row(queue[index]),eligible)
            elif any(r["status"]=="positive" for r in opportunity):
                raise RuntimeError("Wave58 empty scan had positive native opportunity")
        if index is not None:
            pid, admitted = identity(queue[index],self.namespace)
            row.update(presentation_id=pid, admitted_tick=admitted,
                       age_ticks=tick-admitted if admitted is not None else None)
            if admitted is not None and admitted >= tick:
                raise RuntimeError("Fresh replay cannot precede admission")
            if self.specificity is not None:
                row["specificity"] = self.specificity.row(queue[index])
            self.pending = (queue[index],row)
        self.scans.append(row)
        return index,stats

    def capture_factor(self, columns, record, native_factor):
        if self.mass_cap is None:
            return native_factor
        from .replay_mass import bounded_capture_factor
        from .replay_qualification import preview_capture
        if self.pending is None or self.pending[0] is not record or self.mass_plan is not None:
            raise RuntimeError("Missing selected record for replay mass bound")
        items=record["columns"]
        if len({item["id"] for item in items})!=len(items):
            raise ValueError("Duplicate replay columns")
        remaining=max(0.,self.released_cap-self.applied_mass)
        if self.contact_policy is not None and self.contact_policy.support_share is not None and identity(record,self.namespace)[0] is not None:
            from .contact_allocation import plan_split
            from .specificity_consolidation import MODE as SPECIFICITY_MODE, plan_specificity_split
            synapses=[(columns[item["id"]].w_ff,item["pre"]) for item in items]
            if {id(syn) for syn,_ in synapses}!=set(self.selected_masks) or self.allocation_actual or self.allocation_seen or self.concentrated_masks:
                raise RuntimeError("Missing exact fresh post masks at prewrite")
            def preview_partition(f,post):
                return sum(preview_capture(syn,cue,f,contact_mask=self.selected_masks[id(syn)] if post
                           else ~self.selected_masks[id(syn)])[1] for syn,cue in synapses)
            post_preview=lambda f:preview_partition(f,True)
            support_preview=lambda f:preview_partition(f,False)
            if self.contact_policy.mode==SPECIFICITY_MODE:
                plan=plan_specificity_split(post_preview,support_preview,native_factor,remaining,
                    prior_post=self.fresh_post_mass,prior_support=self.fresh_support_mass)
            else:
                plan=plan_split(post_preview,support_preview,native_factor,remaining,self.contact_policy.support_share)
            if self.contact_policy.concentrate_post:
                from .replay_concentration import plan_post_concentration
                if self.contact_policy.preserve_post_rows:
                    from .coverage_concentration import plan_coverage_concentration
                    planner=plan_coverage_concentration
                else:
                    planner=plan_post_concentration
                self.concentrated_masks,receipt=planner(
                    [(item["id"],columns[item["id"]].w_ff,item["pre"]) for item in items],
                    self.selected_masks,plan["post_factor"],plan["post_predicted_l1"])
                plan={**plan,"concentration":receipt,"post_predicted_l1":receipt["predicted_post_l1"],
                      "predicted_l1":receipt["predicted_post_l1"]+plan["support_predicted_l1"]}
            self.mass_plan={"cap":self.mass_cap,"before":self.applied_mass,"factor":plan["factor"],
                            "native_factor":native_factor,"predicted_l1":plan["predicted_l1"],
                            "cycle":self.cycle,"released_cap":self.released_cap,
                            "factor_semantics":("native_partition_authorization_with_bounded_post_concentration"
                                                if "concentration" in plan else "max_of_disjoint_partition_factors"),
                            "allocation":{**plan,"expected_columns":len(synapses)}}
            return plan["factor"]
        def preview(f):
            return sum(preview_capture(columns[item["id"]].w_ff,item["pre"],f,
                contact_mask=self.selected_masks.get(id(columns[item["id"]].w_ff)))[1] for item in items)
        factor,predicted=bounded_capture_factor(preview,native_factor,remaining)
        self.mass_plan={"cap":self.mass_cap,"before":self.applied_mass,"factor":factor,
                        "native_factor":native_factor,"predicted_l1":predicted}
        if self.pace_cycles is not None:
            self.mass_plan.update(cycle=self.cycle,released_cap=self.released_cap)
        return factor

    def capture_function(self, record):
        fn=self._capture_function(record)
        if self.write_journal is None:
            return fn
        if self.pending is None or self.pending[0] is not record:
            raise RuntimeError("Write journal lacks exact selected replay")
        row=self.pending[1]
        def logged(syn,cue,factor,return_stats=True):
            ids=[item["id"] for item in record["columns"] if self.core.moe_cortex.columns[item["id"]].w_ff is syn]
            if len(ids)!=1:
                raise RuntimeError("Write journal lacks exact native column")
            return self.write_journal.capture(ids[0],syn,cue,factor,fn,cohort=row["selected"],
                post_mask=self.selected_masks.get(id(syn)),tick=row["tick"],
                presentation_id=row.get("presentation_id"),return_stats=return_stats)
        return logged

    def _capture_function(self, record):
        from .replay_qualification import qualified_capture
        if not self.wave58 or self.mode!=PERSISTENT_MODE:
            return qualified_capture
        if self.pending is None or self.pending[0] is not record:
            raise RuntimeError("Tag reserve lacks selected admission")
        reserve=self.pending[1]["tag_reserve"]
        allocation=self.mass_plan.get("allocation") if self.mass_plan is not None else None
        if allocation is not None:
            from .contact_specialization import guarded_capture
            def split_capture(syn,cue,factor,return_stats=True):
                sid=id(syn)
                if factor!=allocation["factor"] or sid not in self.selected_masks or sid in self.allocation_seen:
                    raise RuntimeError("Invalid allocated capture write")
                mask=self.selected_masks[sid]
                focus=allocation.get("concentration")
                coverage=focus.get("coverage") if focus else None
                before=syn.w_slow.clone() if coverage is not None else None
                p=guarded_capture(syn,cue,focus["factor"] if focus else allocation["post_factor"],
                                  self.concentrated_masks[sid] if focus else mask,reserve)
                row_receipt={}
                if coverage is not None:
                    from .coverage_concentration import delta_rows
                    cid,=[item["id"] for item in record["columns"] if self.core.moe_cortex.columns[item["id"]].w_ff is syn]
                    actual_rows=delta_rows(cid,syn.w_slow-before)
                    expected=[r for r in coverage["actual"]["rows"] if r["column_id"]==cid]
                    if actual_rows!=expected:
                        raise RuntimeError("Wave72 actual post row write disagrees with native plan")
                    row_receipt={"actual_post_rows":actual_rows}
                s=guarded_capture(syn,cue,allocation["support_factor"],~mask,reserve)
                result={k:p[k]+s[k] for k in p}
                self.allocation_seen.add(sid)
                self.allocation_actual.append({"post_l1":p["applied_transfer_l1"],"support_l1":s["applied_transfer_l1"],
                    "post_contacts":p["matching_synapses"],"support_contacts":s["matching_synapses"],**row_receipt})
                if reserve:
                    self.reserve_receipts.append({k:result[k] for k in
                        ("reserved_contacts","reserved_tag_l1","tag_before_l1","tag_after_l1","applied_transfer_l1")})
                return result if return_stats else result["matching_synapses"]
            return split_capture
        if not reserve and not self.selected_masks:
            return qualified_capture
        def capture(syn,cue,factor,return_stats=True):
            if self.contact_policy is None:
                result=qualified_capture(syn,cue,factor,return_stats=True,tag_reserve=reserve)
            else:
                from .contact_specialization import guarded_capture
                result=guarded_capture(syn,cue,factor,self.selected_masks.get(id(syn)),reserve)
            if reserve:
                self.reserve_receipts.append({k:result[k] for k in
                    ("reserved_contacts","reserved_tag_l1","tag_before_l1","tag_after_l1","applied_transfer_l1")})
            return result if return_stats else result["matching_synapses"]
        return capture

    def captured(self, record, stats, audit, tick):
        if self.pending is None or self.pending[0] is not record or self.pending[1]["tick"] != tick:
            raise RuntimeError("Replay capture lacks exact selected candidate")
        _, row = self.pending
        applied = stats["applied_transfer_l1"]
        if not math.isfinite(applied) or applied < 0:
            raise ValueError("Invalid actual replay transfer")
        if self.mass_cap is not None:
            from .replay_mass import MASS_TOL
            if (self.mass_plan is None or abs(applied-self.mass_plan["predicted_l1"])>MASS_TOL
                    or self.applied_mass+applied>self.released_cap+MASS_TOL):
                raise RuntimeError("Actual replay transfer violated prewrite bound")
            allocation=self.mass_plan.get("allocation")
            if allocation is not None:
                rows=self.allocation_actual
                p=sum(r["post_l1"] for r in rows); s=sum(r["support_l1"] for r in rows)
                if (len(rows)!=allocation["expected_columns"] or abs(p-allocation["post_predicted_l1"])>MASS_TOL
                        or abs(s-allocation["support_predicted_l1"])>MASS_TOL or abs(p+s-applied)>MASS_TOL
                        or s>allocation["support_cap_l1"]+MASS_TOL):
                    raise RuntimeError("Actual partition transfer disagrees with authorized split")
                focus=allocation.get("concentration")
                if focus is not None and (sum(r["post_contacts"] for r in rows)!=focus["planned_nonzero_contacts"]
                        or p>focus["target_post_l1"]+MASS_TOL):
                    raise RuntimeError("Concentration write disagrees with exact prewrite plan")
                self.mass_plan["allocation"]={**allocation,"actual_post_l1":p,"actual_support_l1":s,
                                               "actual_by_column":list(rows)}
                if "specificity" in allocation:
                    from .specificity_consolidation import settle_specificity
                    if row["selected"]!="fresh":
                        raise RuntimeError("Carried transfer cannot finance fresh specificity")
                    ledger=settle_specificity(allocation["specificity"],p,s,
                        prior_post=self.fresh_post_mass,prior_support=self.fresh_support_mass)
                    self.fresh_post_mass=ledger["post_after_l1"]
                    self.fresh_support_mass=ledger["support_after_l1"]
                    self.mass_plan["allocation"]["specificity"]=ledger
                self.concentrated_masks.clear()
                self.allocation_actual.clear()
                self.allocation_seen.clear()
            self.applied_mass+=applied
            if self.write_journal is not None and abs(self.write_journal.native_l1-self.applied_mass)>MASS_TOL:
                raise RuntimeError("Unreconciled cumulative Wave66 journal transfer")
            row={**row,"mass_receipt":{**self.mass_plan,"after":self.applied_mass}}
            self.mass_plan=None
        if self.capacity_mode is not None:
            from .replay_capacity import settle_debt
            self.capacity_debt=settle_debt(self.capacity_debt,row["capacity"],row["selected"],applied)
            row={**row,"capacity":{**row["capacity"],"debt_after":self.capacity_debt}}
        if applied > 0:
            self.positives[row["selected"]] += 1
        if self.specificity is not None:
            self.specificity.observe(row["specificity"],applied>0)
            if self.pace_cycles is not None and applied>0 and row["selected"]=="fresh" and row["specificity"]["lane"]=="distinct":
                self.distinct_mass[row["specificity"]["event_id"]]+=applied
        if self.wave58:
            row={**row,"reserve_receipts":list(self.reserve_receipts)}
            self.reserve_receipts.clear()
        self.captures.append({**row,"transfer": dict(stats),"audit": dict(audit),"positive": applied>0})
        self.selected_masks={}
        self.pending = None


def current_fresh_replay(core):
    scope = _SCOPE.get()
    if scope is None or scope.core is not core or getattr(core,"_evaluation_depth",0):
        return None
    if not core.learning_enabled or not core.life.learning_enabled or core.life.training_active:
        raise RuntimeError("Fresh replay is restricted to native non-training waits")
    cfg = core.life.cfg
    if (not cfg.replay_qualification_enabled or not cfg.replay_audit_enabled
            or cfg.replay_balanced_enabled or cfg.replay_resilience_enabled or cfg.replay_homeostasis_enabled):
        raise RuntimeError("Fresh replay cannot stack incompatible native replay policies")
    return scope


@contextmanager
def fresh_replay_scope(core, mode, fresh, *, namespace="wave55", specificity=None, wave58=False, mass_cap=None, pace_cycles=None, pace_cycle_ticks=None, event_mass_fair=False, capacity_mode=None, lead_mode=None, contact_audit=False,contact_policy=None,write_journal=None):
    if (_SCOPE.get() is not None or getattr(core,"_evaluation_depth",0)
            or not core.chemistry.is_awake):
        raise RuntimeError("Exclusive awake replay experiment required")
    scope = FreshReplay(core,mode,fresh,namespace,specificity,wave58=wave58,mass_cap=mass_cap,pace_cycles=pace_cycles,pace_cycle_ticks=pace_cycle_ticks,event_mass_fair=event_mass_fair,capacity_mode=capacity_mode,lead_mode=lead_mode,contact_audit=contact_audit,contact_policy=contact_policy,write_journal=write_journal)
    token = _SCOPE.set(scope)
    try:
        current_fresh_replay(core)
        yield scope
        if scope.pending is not None:
            raise RuntimeError("Unconsumed fresh replay capture")
    finally:
        _SCOPE.reset(token)
