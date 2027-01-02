"""Read-only current revalidation after an external disambiguation answer.
Old planner is independently checked on the old Map. Current closure is always
fresh and independently complete; old branches are predictions only. External
actual observation removal is not performed here. Explicit current hypotheses
remain conditional. No stale branch receipt becomes current evidence.
"""
from dataclasses import dataclass,replace
from .proofs import MAX_WORK
from .law_catalog import CatalogBudget
from .repair_reasoning import RepairBudget,RepairAnalysis,certified_repair_analysis
from .repair_perspective import (PerspectiveHypothesis,PerspectiveResult,
                                 certified_perspective)
from .repair_questions import (QuestionBudget,QuestionPlan,Outcome,
                               verify_question_plan,plan_questions)

@dataclass(frozen=True)
class Followup:
    status:str
    reason:str
    old_pin:object
    current_pin:object
    answered:tuple[tuple[str,str,str,str],...]
    node_id:int|None
    predicted:tuple[Outcome,...]
    actual:tuple[Outcome,...]
    current:object|None
    next_question:tuple[str,str]|None
    new_plan:QuestionPlan|None
    old_verification_work:int
    current_work:int
    comparison_work:int
    planning_work:int
    work:int
    complete:bool
    hkb_support:bool=False
    source_authority:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

class _Limit(Exception):pass

def followup(binding,old_world,old_laws,old_source,old_plan,world,laws,*,pin,query,
             current_hypothesis=None,total_work_units,repair_budget=RepairBudget(),
             catalog_budget=CatalogBudget(),question_budget=QuestionBudget(),
             mode='validate'):
    """Validate path against the complete current closure; optional cold replan.
    Current hypothesis must explicitly retain old conditioned assumptions, if any.
    A resolved answer must be a current singleton among old observed alternatives
    or a current explicitly pinned valid hypothesis selecting such an alternative.
    Scope/digest/relevant slot value changes beyond these answers are drift.
    Same-value source changes do not choose a value; fresh current receipts are
    used. Current closure may visit fewer slots after a condition is resolved.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or mode not in ('validate','cold'):raise ValueError('invalid caps/mode')
    ov=cw=cmp=pw=0;answered=[];node=None;pred=actual=();current=newplan=None;next_q=None
    op=getattr(old_plan,'pin',None)
    def finish(status,reason,complete=False):
        return Followup(status,reason,op,pin,tuple(answered) if complete else (),node if complete else None,pred,actual,current,next_q if complete else None,newplan,ov,cw,cmp,pw,ov+cw+cmp+pw,complete)
    def remaining():return total_work_units-ov-cw-cmp-pw
    def charge(n=1):
        nonlocal cmp
        if n>remaining():raise _Limit('work_limit')
        cmp+=n
    try:
        if type(old_plan) is not QuestionPlan:return finish('refused','old_plan_required')
        vh=old_plan.hypothesis
        v=verify_question_plan(binding,old_world,old_laws,old_source,old_plan,pin=op,query=query,hypothesis=vh,
                               budget=replace(question_budget,max_work_units=min(remaining(),question_budget.max_work_units)),repair_budget=repair_budget,catalog_budget=catalog_budget)
        ov=v.work
        if not v.ok:return finish('refused','old_plan:'+v.reason)
        charge(1)
        if pin.owner!=op.owner or pin.context!=op.context or pin.source_sha256!=op.source_sha256:return finish('drift','owner_or_context_changed')
        if vh is not None:
            if type(current_hypothesis) is not PerspectiveHypothesis:return finish('refused','old_hypothesis_requires_explicit_current_reassertion')
            charge(len(vh.choices)+len(vh.sources)+len(current_hypothesis.choices)+len(current_hypothesis.sources))
            if not set(vh.choices)<=set(current_hypothesis.choices) or not set(vh.sources)<=set(current_hypothesis.sources):return finish('drift','prior_hypothesis_not_retained')
        if current_hypothesis is None:
            c=certified_repair_analysis(binding,world,pin,query,laws,total_work_units=remaining(),budget=repair_budget,catalog_budget=catalog_budget,shared=True,indexed=True,completeness_mode='partition')
        else:
            c=certified_perspective(binding,world,pin,query,laws,current_hypothesis,total_work_units=remaining(),budget=repair_budget,catalog_budget=catalog_budget,shared=True,indexed=True)
        cw=c.work
        if not c.complete:return finish('refused','current_closure:'+c.reason)
        current=c.result
        if type(current) is PerspectiveResult:
            if not current.admissible:return finish('refused','current_hypothesis:'+current.status)
            a=current.analysis
        else:a=current
        if type(a) is not RepairAnalysis:return finish('refused','current_repair_required')
        olda=old_source.analysis if type(old_source) is PerspectiveResult else old_source
        charge(1+len(a.slots)+len(olda.slots)+len(a.cases)+len(a.fixed_choices))
        oldslots={(s.subject,s.predicate):s for s in olda.slots}
        newslots={(s.subject,s.predicate):s for s in a.slots}
        fixed={(s.subject,s.predicate):s.object for s in a.fixed_choices}
        out=set()
        for case in a.cases:
            charge(1+len(case.values)+(0 if case.conflict is None else len(case.conflict[2])))
            out.add(Outcome(case.status,tuple(v for v,_ in case.values),None if case.conflict is None else case.conflict[:2],() if case.conflict is None else tuple(v for v,_ in case.conflict[2])))
        charge(len(out)*(1+len(out).bit_length()));actual=tuple(sorted(out))
        if mode=='cold':
            newplan=plan_questions(binding,world,laws,current,pin=pin,query=query,hypothesis=current_hypothesis,
                                   budget=replace(question_budget,max_work_units=min(remaining(),question_budget.max_work_units)),repair_budget=repair_budget,catalog_budget=catalog_budget,method=old_plan.method)
            pw=newplan.work
            if not newplan.plan_complete:return finish('refused','cold_replan:'+newplan.reason)
            nv=verify_question_plan(binding,world,laws,current,newplan,pin=pin,query=query,hypothesis=current_hypothesis,
                                    budget=replace(question_budget,max_work_units=min(remaining(),question_budget.max_work_units)),repair_budget=repair_budget,catalog_budget=catalog_budget)
            pw+=nv.work
            if not nv.ok:return finish('refused','cold_replan_verification:'+nv.reason)
        if pin.catalog_digest!=op.catalog_digest:return finish('drift','catalog_changed')
        node=old_plan.root_id;allowed={}
        while old_plan.nodes[node].slot is not None:
            charge();n=old_plan.nodes[node];key=n.slot;s=newslots.get(key);os=oldslots[key]
            if s is None:return finish('drift','question_no_longer_currently_demanded')
            charge(len(s.groups)+len(os.groups)+len(n.answers))
            oldvals=tuple(v for v,_ in os.groups);vals=tuple(v for v,_ in s.groups)
            if not s.functional or not set(vals)<=set(oldvals):return finish('drift','new_question_alternative_or_schema')
            if not vals:return finish('unresolved','queried_slot_missing')
            if len(vals)==1:
                if pin.generation==op.generation:return finish('refused','no_current_actual_revision')
                answer=vals[0];basis='current_observed_singleton'
            elif key in fixed:
                answer=fixed[key];basis='explicit_current_hypothesis'
            else:next_q=key;break
            branches=dict(n.answers)
            if answer not in branches:return finish('drift','answer_outside_old_plan')
            answered.append((*key,answer,basis));allowed[key]=answer;node=branches[answer]
        charge(len(old_plan.nodes[node].outcomes));pred=old_plan.nodes[node].outcomes
        # All currently demanded logical slots must match the old certified
        # evidence, except actual answer removals or explicit conditions.
        # The old scope can shrink only if now-unreachable slots are not demanded.
        for key,s in newslots.items():
            os=oldslots.get(key);charge(1+len(s.groups)+(0 if os is None else len(os.groups)))
            if os is None:return finish('drift','new_currently_demanded_slot')
            vals=tuple(v for v,_ in s.groups);oldvals=tuple(v for v,_ in os.groups)
            if s.functional!=os.functional:return finish('drift','slot_schema_changed')
            if vals!=oldvals and not (key in allowed and vals==(allowed[key],)):return finish('drift','nonanswer_logical_evidence_changed')
        # No unrelated explicit branch-conditioning is silently injected.
        charge(len(fixed)+len(olda.fixed_choices))
        oldfixed={(x.subject,x.predicate):x.object for x in olda.fixed_choices}
        if any(oldfixed.get(k)!=v and allowed.get(k)!=v for k,v in fixed.items()):return finish('drift','additional_hypothesis_outside_answer')
        if current_hypothesis is not None:
            prior_choices=set(() if vh is None else vh.choices);prior_sources=set(() if vh is None else vh.sources)
            charge(len(current_hypothesis.choices)+len(current_hypothesis.sources))
            for choice in current_hypothesis.choices:
                if choice not in prior_choices and allowed.get((choice.subject,choice.predicate))!=choice.object:return finish('drift','additional_explicit_choice_outside_answer')
            for req in current_hypothesis.sources:
                charge(len(req.slots))
                if req not in prior_sources and any((x.subject,x.predicate) not in allowed for x in req.slots):return finish('drift','additional_source_scope_outside_answer')
        if actual!=pred:return finish('drift','predicted_current_outcome_mismatch')
        return finish('advanced' if answered else 'unresolved' if next_q else 'no_question','current_closure_matches_prediction',True)
    except _Limit as e:return finish('refused',str(e))
    except (TypeError,ValueError,AttributeError,KeyError,IndexError) as e:return finish('refused','invalid_input:'+str(e))
