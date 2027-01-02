"""Incremental demand/product-state runner with one independent final proof.

The authorized declared path footprint drives missing-slot requests. This
engine does not prove or write facts while exploring. All definitive output
requires a full separate semantic proof over the final current view, plus
independent live validation; no intermediate demand receipt is a proof.
"""
from dataclasses import dataclass,replace

from .extraction import ExtractionBudget,GraphRequest,extract_view,extend_view,verify_current_view
from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
from .path_extraction import PathPlan,PathSpec,PlanLimits
from .proofs import Query,Rule,reason,MAX_WORK
from .demand_engine import ProductDemand
from .interleaved_demand import InterleavedDemand
from .conflict_refusal import find_conflict_witness,ConflictRefusal
from .verified_map_lease import QueryToken,issue_verified_lease
from .budgeted_recurrent import _ordinary_final_bound


@dataclass(frozen=True)
class DemandSelection:
    targets: tuple[tuple[str,str],...]
    work: int
    status: str="selected"


@dataclass(frozen=True)
class DemandRead:
    owner: str
    generation: str
    context: str
    budget: int
    mode: str
    type_work: int
    seed_work: int
    issue_work: int
    demand_work: int
    selection_work: int
    reserve_work: int
    extension_work: int
    proof_work: int
    final_work: int
    steps: tuple
    result: object | None
    view: object | None
    stop: str
    final_verified: bool
    demand_closed: bool
    demand_conflict: bool
    proof_evaluations: int
    execution_permitted: bool=False
    conflict_evaluations: int=0

    @property
    def work_units(self):
        return (self.type_work+self.seed_work+self.issue_work+self.demand_work+
                self.selection_work+self.reserve_work+self.extension_work+
                self.proof_work+self.final_work)


def demand_read_hkb(binding:HKBReadBinding,world,query:Query,laws:tuple,*,
                    owner:str,context:str,budget:int,shape:ExtractionBudget,
                    mode:str="lease",proof_reserve:tuple[int,int]=(1,3),
                    limits:PlanLimits=PlanLimits(max_states=4096),
                    max_rounds:int=16,batch_limit:int|None=None,selector=None,
                    force_rules:bool=True,trusted_updates:bool=True,
                    guard_mode:str="wait_all",minimal_conflict:bool=False)->DemandRead:
    """Bounded same-owner demand loop with independent final proof and replay.

    selector, if supplied, receives (engine,step,actual available selection
    cap,batch_limit) and returns DemandSelection. It may use only observable
    pending deltas/priority records, not hidden owner topology. Its actual
    measured work and O(K) selected membership validation share the budget.
    Default deterministic insertion-order batches need no priority agenda.
    """
    if (not isinstance(binding,HKBReadBinding) or binding.source_sha256!=PINNED_CORE_SHA256 or
            not _binding_current(binding) or type(world) is not binding.map_type):
        raise ValueError("actual pinned HKB binding and Map required")
    if (not isinstance(query,Query) or type(laws) is not tuple or len(laws)>32 or
            type(budget) is not int or not 0<=budget<=MAX_WORK or
            not isinstance(shape,ExtractionBudget) or not isinstance(limits,PlanLimits) or
            mode not in ("lease","ordinary") or type(force_rules) is not bool or
            type(trusted_updates) is not bool or type(minimal_conflict) is not bool or
            guard_mode not in ("wait_all","interleaved") or
            type(max_rounds) is not int or not 1<=max_rounds<=64 or
            (batch_limit is not None and (type(batch_limit) is not int or batch_limit<1)) or
            type(proof_reserve) is not tuple or len(proof_reserve)!=2 or
            any(type(x) is not int for x in proof_reserve) or
            not 0<=proof_reserve[0]<proof_reserve[1] or
            (selector is not None and not callable(selector))):
        raise ValueError("invalid bounded demand-read request")
    generation=world.version;scope=world.scope_versions.get(context,"")
    type_work=seed_work=issue_work=demand_work=selection_work=reserve_work=extension_work=proof_work=final_work=0
    steps=[];view=None;verified=False;step=None;proof_evaluations=0;conflict_evaluations=0
    def used():
        return (type_work+seed_work+issue_work+demand_work+selection_work+reserve_work+
                extension_work+proof_work+final_work)
    def finish(stop,result=None):
        out=DemandRead(owner,generation,context,budget,mode,type_work,seed_work,issue_work,
                       demand_work,selection_work,reserve_work,extension_work,proof_work,
                       final_work,tuple(steps),result,view,stop,verified,
                       bool(step and step.closed),bool(step and step.conflict),proof_evaluations,
                       conflict_evaluations=conflict_evaluations)
        if out.work_units>budget:raise AssertionError("pooled demand budget exceeded")
        return out
    # Match the actual HKB type/pin work of reserve-aware recurrent controls.
    required=2+int(query.object is not None)
    if required>budget:return finish("type_budget")
    type_work=required
    role=world.schema.get(query.predicate)
    if (role is None or world.entities.get(query.subject)!=role.domain or
            (query.object is not None and world.entities.get(query.object)!=role.target)):
        return finish("ill_typed_query")
    rules=[];spec=[];ids=set();roles={query.predicate}
    for l in laws:
        if (type(l) is not binding.law_type or l.head!=query.predicate or l.key in ids or
                type(l.path) is not tuple or not 1<=len(l.path)<=4 or len(l.fit_versions)>64):
            return finish("invalid_law")
        need=2+len(l.path)+(2 if l.guard else 0)+len(l.fit_versions)
        if used()+need>budget:return finish("law_type_budget")
        type_work+=need
        if any(world.scope_versions.get(k)!=pin for k,pin in l.fit_versions):
            return finish("stale_law")
        try:
            rules.append(Rule.from_hkb(world,l,query.subject));spec.append(PathSpec.from_hkb(l))
        except (ValueError,TypeError,KeyError,AttributeError):
            return finish("invalid_law")
        ids.add(l.key);roles.update(l.path)
        if l.guard:roles.add(l.guard[0])
    if len(roles)>shape.max_roles:return finish("role_budget")
    plan=PathPlan(owner,generation,context,query.subject,query.predicate,tuple(spec),scope)
    req=GraphRequest(owner,generation,context,(query.predicate,),1,subjects=(query.subject,),
                     expected_scope_version=scope,domain_dispatch=False)
    initial=extract_view(world,req,replace(shape,max_work_units=min(shape.max_work_units,
                                                                  budget-used())),owner=owner)
    seed_work=initial.cost.work_units
    view=replace(initial,roles=plan.roles,complete=False,reason="head_only_seed")
    token=QueryToken(plan.digest)
    lease=None
    if mode=="lease":
        issued=issue_verified_lease(binding,world,view,replace(shape,max_work_units=min(
            shape.max_work_units,budget-used())),owner=owner,token=token)
        issue_work=issued.work_units;lease=issued.lease
        if lease is None:return finish("issue_"+issued.status)
    else:
        iv=verify_current_view(world,view,replace(shape,max_work_units=min(
            shape.max_work_units,budget-used())),owner=owner)
        issue_work=iv.work_units
        if not iv.ok:return finish("issue_"+iv.reason)
    hold=(budget-used())*proof_reserve[0]//proof_reserve[1]
    engine_type=ProductDemand if guard_mode=="wait_all" else InterleavedDemand
    engine=engine_type(plan,limits=limits,force_rules=bool(force_rules and laws),
                         query_object=query.object,emit_deltas=selector is not None,
                         materialize_pending=selector is None,max_edges=min(4096,shape.max_edges),
                         max_slots=min(4096,shape.max_lookups+1),trusted_updates=trusted_updates)
    requested=()
    previous_for_update=None
    attempts=set()
    stop="round_limit"
    for _ in range(max_rounds):
        if world.version!=generation or world.scope_versions.get(context,"")!=scope:
            return finish("snapshot_changed")
        if mode=="lease":
            F=lease.final_work_bound()
        else:
            F=_ordinary_final_bound(view)
            check=len(view.slots)+1
            if budget-used()<F+hold+check:
                stop="final_or_proof_reserve";break
            reserve_work+=check
        available=budget-used()-F-hold
        if available<=0:
            stop="final_or_proof_reserve";break
        step=engine.advance(view,available,requested=requested,previous_view=previous_for_update)
        demand_work+=step.cost.work_units
        steps.append(step)
        if step.closed or step.conflict:
            stop=step.status;break
        if step.status in ("demand_work_budget","demand_state_budget","demand_transition_budget",
                           "invalid_monotone_view","stopped"):
            stop=step.status;break
        if not step.pending_count:
            stop="no_pending";break
        count=min(step.pending_count,batch_limit or step.pending_count,shape.max_role_checks)
        if selector is None:
            targets=step.pending[:count]
        else:
            avail=budget-used()-F-hold
            if avail<=0:
                stop="selection_budget";break
            chosen=selector(engine,step,avail,count)
            if (not isinstance(chosen,DemandSelection) or type(chosen.work) is not int or
                    not 0<=chosen.work<=avail or type(chosen.targets) is not tuple or
                    len(chosen.targets)>count):
                raise ValueError("invalid measured demand selection")
            selection_work+=chosen.work
            targets=chosen.targets
            if len(targets)>budget-used()-F-hold:
                stop="selection_validation_budget";break
            selection_work+=len(targets)
            if (any(type(k) is not tuple or len(k)!=2 or not all(type(v) is str for v in k)
                    for k in targets) or len(set(targets))!=len(targets) or
                    not all(engine.is_pending(k) for k in targets)):
                return finish("invalid_selected_slot")
            if not targets:
                stop=chosen.status;break
        if not targets:
            stop="no_selected_slot";break
        state=(view.view_digest,targets)
        if state in attempts:
            stop="repeated_no_progress";break
        attempts.add(state)
        available=budget-used()-hold
        if mode=="lease":
            x=lease.extend(world,targets,shape,owner=owner,token=token,expected_view=view,
                           max_total_work_units=available,reserve_final=True)
        else:
            # Strong conservative ordinary control: prior full verification
            # F, final current F, incremental at most3K+n, final growth4K+2n.
            k=min(len(targets),shape.max_lookups,shape.max_role_checks,max(0,(available-2*F)//7))
            if k<=0:
                stop="extension_final_reserve";break
            n=max(0,(available-2*F-7*k)//3)
            targets=targets[:k]
            eb=replace(shape,max_roles=min(shape.max_roles,k),max_role_checks=k,max_lookups=k,
                       max_rows=min(shape.max_rows,n),max_edges=min(shape.max_edges,n),
                       max_work_units=min(shape.max_work_units,3*k+n))
            x=extend_view(world,view,targets,eb,owner=owner,verification_budget=shape,
                          max_total_work_units=F+eb.max_work_units)
        extension_work+=x.work_units
        if x.status=="refused":
            stop="extension_refused";break
        requested=targets
        if x.view.view_digest==view.view_digest:
            if selector is None:
                stop="no_progress";break
            # Agenda may reinsert a failed target or choose an alternative
            # from remaining exact pending states. Bounded by repeat guard.
        previous_for_update=view
        view=x.view
    # One independent semantic proof, never a repeated partial proof oracle.
    if mode=="lease":F=lease.final_work_bound()
    else:F=_ordinary_final_bound(view)
    remaining=budget-used()
    r=None;local_conflict=None;conflict_stop=None
    if remaining>F:
        if minimal_conflict and step is not None and step.conflict and step.conflict_slot is not None:
            # Independent local prefix/guard witness, not a positive full
            # proof. Actual current-view final validation still mandatory.
            candidate=find_conflict_witness(view,plan,step.conflict_slot,remaining-F,
                                            expected_plan_digest=plan.digest)
            proof_work=candidate.work;conflict_evaluations=1
            local_conflict=candidate.witness;conflict_stop=candidate.reason
        else:
            r=reason(view,query,tuple(rules),current_owner=owner,current_generation=generation,
                     current_scope_version=scope,current_law_versions=world.scope_versions,
                     budget=remaining-F,force_rules=bool(force_rules and laws),shared_prefix=True)
            proof_work=r.work;proof_evaluations=1
    final_budget=replace(shape,max_work_units=min(shape.max_work_units,budget-used()))
    if mode=="lease":
        f=lease.finalize(world,final_budget,owner=owner,token=token,expected_view=view)
        final_work=f.work_units;verified=f.ok
    else:
        f=verify_current_view(world,view,final_budget,owner=owner)
        final_work=f.work_units;verified=f.ok
    if not verified:return finish("final_"+f.reason)
    if local_conflict is not None:
        if local_conflict.view_digest!=view.view_digest:
            return finish("conflict_view_mismatch")
        why="conflicting_conclusion" if local_conflict.kind=="head" else "conflicting_derivation"
        return finish("minimal_local_refusal",ConflictRefusal(local_conflict,reason=why))
    if conflict_evaluations:
        return finish("minimal_conflict_"+str(conflict_stop))
    if r is None:return finish("final_proof_budget")
    # Demand closure is not itself a proof. Require both independent semantic
    # replay and final live validation; an incomplete demand may keep only a
    # provisional diagnostic, never a positive/refused/unknown authority.
    if step is None or not(step.closed or step.conflict):
        return finish("demand_incomplete:"+stop)
    if (step.conflict and r.status!="refused") or (step.closed and r.status=="hypothesis"):
        return finish("demand_proof_mismatch")
    return finish(r.status,r)
