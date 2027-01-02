"""Read-only recursive why-not requalification across external current cuts.

Both cuts and the complete caller catalogue are explicit. Prior questions are
verified only at their old current snapshot; they are never authority at the
new snapshot. All current answers/cause questions are recomputed by the
ordinary independently certified current operation. A missing question's
disappearance does not resolve its slot: inspect actual current rows, or use
a same-call independently verified current retained-empty question.
"""
from dataclasses import dataclass
from .regular_why_not import (WhyNotResult,WhyNotBudget,WhyNotVerification,MissingQuestion,
    explain_right_why_not,verify_right_why_not,_Meter,_key)
from .regular_empty_census import (EmptyCensusResult,EmptySlotQuestion,read_right_empty_census,
    verify_right_empty_census)
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .law_catalog import CatalogBudget,CatalogPin
from .hkb_direct import HKBReadBinding,_binding_current
from .extraction import _edge
from .proofs import Query,Receipt,MAX_WORK

@dataclass(frozen=True)
class CurrentObservedValue:
    object:str
    receipts:tuple[Receipt,...]

@dataclass(frozen=True)
class SlotFollowup:
    subject:str
    predicate:str
    domain:str
    target_type:str
    owner:str
    generation:str
    context:str
    scope_version:str
    status:str # observed_now | conflicting_observations_now | still_empty_demanded | still_empty_not_questioned
    values:tuple[CurrentObservedValue,...]
    current_question_present:bool
    added_cause_keys:tuple
    removed_cause_keys:tuple
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class WhyNotFollowup:
    status:str
    reason:str
    old_pin:CatalogPin
    current_pin:CatalogPin
    query:Query
    target:str|None
    goal_before:str|None
    goal_after:str|None
    old_receipt_current_rejected:bool
    current:object|None
    previous_questions:tuple[SlotFollowup,...]
    newly_exposed_questions:tuple
    work:int
    prior_verification_work:int
    stale_rejection_work:int
    current_work:int
    comparison_work:int
    direct_current_slots:int
    reused_current_empty_slots:int
    complete:bool
    lineage_authenticated:bool=False
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

def _goal(r,target,m):
    m.charge(1+len(r.closure.values))
    values=r.closure.values
    if target is not None:
        for v in values:
            if v.object==target:return 'observed' if v.status=='observed' else 'conditional'
        return 'unknown'
    if not values:return 'unknown'
    kinds={v.status for v in values}
    return 'observed' if kinds=={'observed'} else 'conditional' if kinds=={'conditional_law'} else 'observed_and_conditional'

def _cause_keys(q,m):
    if q is None:return set()
    cs=getattr(q,'causes',())
    m.charge(len(cs));return {_key(c) for c in cs}

def _canonical(xs,m):
    m.charge(len(xs)*(1+len(xs).bit_length()));return tuple(sorted(xs))

def _index(qs,m):
    d={}
    for q in qs:
        m.charge();k=q.subject,q.predicate
        if k in d:raise _Refuse('duplicate_question')
        d[k]=q
    return d

def _compare(world,pin,prior,current,*,mode,budget,m):
    old=_index(prior.questions,m);new=_index(current.questions,m)
    out=[];direct=reused=rows_checked=0
    for k in _canonical(old,m):
        u,p=k;q=old[k];nq=new.get(k);m.charge()
        role=world.schema.get(p)
        if role is None or world.entities.get(u)!=role.domain or (role.domain,role.target)!=(q.domain,q.target_type):raise _Refuse('old_question_type_changed')
        a=_cause_keys(q,m);b=_cause_keys(nq,m)
        added=_canonical(b-a,m);removed=_canonical(a-b,m);m.charge(len(a)+len(b))
        if mode=='retained_current' and nq is not None:
            # CURRENT qualified result independently verified the empty slot.
            # No prior certificate or current nonempty/source claim reused.
            reused+=1;values=();status='still_empty_demanded'
        else:
            m.charge(2);facts=world.lookup(pin.context,u,p);direct+=1
            if type(facts) is not tuple:raise _Refuse('invalid_actual_current_lookup')
            if len(facts)>budget.max_rows-rows_checked:raise _Stop('followup_row_limit')
            m.charge(len(facts));rows_checked+=len(facts);group={}
            for f in facts:
                edge=_edge(world,f,u,p,pin.context,pin.scope_version,role)
                group.setdefault(edge.object,[]).append(Receipt(edge.id,edge.source,edge.version,edge.scope_version))
            m.charge(len(group)*(1+len(group).bit_length()))
            values=tuple(CurrentObservedValue(v,tuple(group[v])) for v in sorted(group))
            if nq is not None and values:raise _Refuse('current_empty_question_nonempty')
            status='conflicting_observations_now' if role.functional and len(values)>1 else 'observed_now' if values else 'still_empty_demanded' if nq is not None else 'still_empty_not_questioned'
        m.charge(1+len(values));out.append(SlotFollowup(u,p,role.domain,role.target,pin.owner,pin.generation,pin.context,pin.scope_version,status,values,nq is not None,added,removed))
    # New current questions are current qualified items only. Their newly
    # appearing cause labels are not claims of why the exogenous revision
    # occurred or whether completing any slot is sufficient for the goal.
    m.charge(len(old)+len(new));added=tuple(new[k] for k in _canonical(new.keys()-old.keys(),m))
    return tuple(out),added,direct,reused

def followup_right_why_not(binding,old_world,old_pin,old_laws,prior,world,pin,laws,query,*,target=None,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),why_budget=WhyNotBudget(),mode='retained_current',shared=False):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(mode) is not str or mode not in ('retained_current','all_slots') or type(shared) is not bool:raise ValueError('bounded current why-not followup required')
    pre=_Meter(total_work_units);ov=sv=cw=cmp=0;gb=ga=None;stale=False
    def out(status,reason,cur=None,old=(),new=(),direct=0,reused=0,complete=False):
        result=WhyNotFollowup(status,reason,old_pin,pin,query,target,gb,ga,stale,cur,old,new,pre.work+ov+sv+cw+cmp,ov,sv,cw,pre.work+cmp,direct,reused,complete)
        assert result.work<=total_work_units
        return result
    rem=lambda:total_work_units-pre.work-ov-sv-cw-cmp
    try:
        pre.charge()
        if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(old_world) is not binding.map_type or type(world) is not binding.map_type:raise _Refuse('actual_pinned_HKB_required')
        if type(old_pin) is not CatalogPin or type(pin) is not CatalogPin or type(query) is not Query or query.object is not None:raise _Refuse('current_catalog_and_open_typed_query_required')
        if type(prior) is WhyNotResult:verify=verify_right_why_not;read=explain_right_why_not;extra={'shared':shared}
        elif type(prior) is EmptyCensusResult:verify=verify_right_empty_census;read=read_right_empty_census;extra={}
        else:raise _Refuse('prior_explicit_why_not_receipt_required')
        pre.charge()
        if (old_pin.owner,old_pin.context,old_pin.source_sha256)!=(pin.owner,pin.context,pin.source_sha256):raise _Refuse('owner_context_or_binding_drift')
        if old_pin.generation!=old_world.version or pin.generation!=world.version or old_pin.scope_version!=old_world.scope_versions.get(old_pin.context,'') or pin.scope_version!=world.scope_versions.get(pin.context,''):raise _Refuse('stale_snapshot')
        if old_pin.generation==pin.generation:return out('unchanged_snapshot','no_distinct_current_content_generation')
        if (old_pin.catalog_digest,old_pin.law_count)!=(pin.catalog_digest,pin.law_count):return out('catalog_drift','explicit_new_query_required_for_changed_law_menu')
        # Prior verifier reconstructs complete OLD independently current proof
        # and causes. No previous read object or source receipt is trusted.
        opts=dict(target=target,budget=budget,catalog_budget=catalog_budget,why_budget=why_budget)
        v=verify(binding,old_world,old_pin,query,old_laws,prior,total_work_units=rem(),**opts);ov=v.work
        if not v.ok:return out('refused','prior_receipt:'+v.reason)
        # Explicit stale receipt challenge under the NEW current cut. This
        # should fail on the pin before inspecting any old evidence.
        x=verify(binding,world,pin,query,laws,prior,total_work_units=rem(),**opts);sv=x.work
        if x.ok:return out('refused','prior_receipt_unexpectedly_current')
        if x.reason not in ('invalid_why_not_result','invalid_empty_census_result'):return out('deferred','stale_receipt_challenge:'+x.reason)
        stale=True
        m=_Meter(rem());gb=_goal(prior,target,m);cmp=m.work
        current=read(binding,world,pin,query,laws,total_work_units=rem(),**opts,**extra);cw=current.work
        if not current.complete:
            ga='conflict_refused' if current.reason=='observed_functional_conflict' else 'refused' if current.status in ('refused','ineligible') else 'unqualified'
            return out('current_refused' if current.status in ('refused','ineligible') else 'deferred','current:'+current.reason)
        # All new observations and questions are current independently
        # qualified, not re-pinned prior bytes.
        m=_Meter(rem());ga=_goal(current,target,m)
        old,new,direct,reused=_compare(world,pin,prior,current,mode=mode,budget=budget,m=m)
        cmp+=m.work
        return out('followup_complete','exact_current_slot_transitions_not_causal_sufficiency',current,old,new,direct,reused,True)
    except _Stop as ex:
        # Meter for goal-before OR comparison may have made partial work.
        if 'm' in locals():cmp+=m.work if 'current' in locals() else max(0,m.work-cmp)
        return out('deferred',str(ex))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
        if 'm' in locals():cmp+=m.work if 'current' in locals() else max(0,m.work-cmp)
        return out('refused',str(ex))

def verify_right_why_not_followup(binding,old_world,old_pin,old_laws,prior,world,pin,laws,query,result,*,target=None,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),why_budget=WhyNotBudget(),shared=False):
    """Independent fresh exact all-slot replay of a complete followup."""
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded full followup verification')
    m=_Meter(total_work_units)
    try:
        m.charge()
        if type(result) is not WhyNotFollowup or result.complete is not True or result.status!='followup_complete' or result.reason!='exact_current_slot_transitions_not_causal_sufficiency' or result.old_pin!=old_pin or result.current_pin!=pin or result.query!=query or result.target!=target or result.execution_permitted is not False or result.write_permitted is not False or result.hkb_support_qualified is not False or result.lineage_authenticated is not False or result.old_receipt_current_rejected is not True:
            raise _Refuse('invalid_followup')
        typ=WhyNotResult if type(prior) is WhyNotResult else EmptyCensusResult if type(prior) is EmptyCensusResult else None
        qtype=MissingQuestion if typ is WhyNotResult else EmptySlotQuestion
        if typ is None or type(result.current) is not typ or type(result.previous_questions) is not tuple or type(result.newly_exposed_questions) is not tuple or len(result.previous_questions)>why_budget.max_questions or len(result.newly_exposed_questions)>why_budget.max_questions:
            raise _Refuse('invalid_followup_payload')
        for q in result.previous_questions:
            m.charge()
            if type(q) is not SlotFollowup or type(q.status) is not str or q.status not in ('observed_now','conflicting_observations_now','still_empty_demanded','still_empty_not_questioned') or type(q.current_question_present) is not bool or q.execution_permitted is not False or q.write_permitted is not False or type(q.values) is not tuple or type(q.added_cause_keys) is not tuple or type(q.removed_cause_keys) is not tuple or not all(type(v) is str for v in (q.subject,q.predicate,q.domain,q.target_type,q.owner,q.generation,q.context,q.scope_version)):
                raise _Refuse('invalid_followup_slot')
            m.charge(len(q.added_cause_keys)+len(q.removed_cause_keys))
            for v in q.values:
                m.charge()
                if type(v) is not CurrentObservedValue or type(v.object) is not str or type(v.receipts) is not tuple or not v.receipts:
                    raise _Refuse('invalid_followup_observation')
                m.charge(len(v.receipts))
                if not all(type(x) is Receipt for x in v.receipts):raise _Refuse('invalid_followup_receipt')
        m.charge(len(result.newly_exposed_questions))
        if not all(type(q) is qtype for q in result.newly_exposed_questions):raise _Refuse('invalid_new_question_type')
        cold=followup_right_why_not(binding,old_world,old_pin,old_laws,prior,world,pin,laws,query,target=target,total_work_units=total_work_units-m.work,budget=budget,catalog_budget=catalog_budget,why_budget=why_budget,mode='all_slots',shared=shared)
        if not cold.complete:return WhyNotVerification(False,cold.reason,m.work+cold.work)
        # All evidence and classifications must match the fresh current replay;
        # logical work/reuse metrics may differ by explicit method.
        ok=(cold.goal_before,cold.goal_after,cold.current,cold.previous_questions,cold.newly_exposed_questions)==(result.goal_before,result.goal_after,result.current,result.previous_questions,result.newly_exposed_questions)
        return WhyNotVerification(ok,'independent_all_current_slot_followup' if ok else 'followup_replay_mismatch',m.work+cold.work)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return WhyNotVerification(False,str(ex),m.work)
