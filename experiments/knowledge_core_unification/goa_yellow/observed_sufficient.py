"""Experimental explicit observed-sufficient else conditional single answer.

Different caller objective than complete conditional closure. Only current
functional open head, all direct observation rows/conflicts independently
verified. Raw law authority/conditional alternatives not evaluated or claimed
on observed branch. Exact complete conditional fallback *only* on independently
verified missing current slot. No automatic intent inference, default, write,
native action or knowledge promotion.
"""
from dataclasses import dataclass,replace
from typing import Any
from .proofs import Query
from .law_catalog import (CatalogPin,CatalogBudget,MAX_WORK,_Meter,_Limit,_Invalid,
                          _pin_current,_declare,_text,issue_law_catalog)
from .hkb_direct import HKBReadBinding,_binding_current
from .fact_dispatch import FactOnlyQuery,FactBudget,_observe
from .extraction import (EdgeRef,SlotEvidence,GraphRequest,ExtractionBudget,
                         extract_view,verify_current_view,matches_direct_view_request,_edge,
                         _local_component_types,_require_role,NoncanonicalHKBComponent)

from .cognitive_types import (ObservedSufficientTask, OBSERVED_SUFFICIENT_OBJECTIVE as OBJECTIVE,
                              CognitiveResult)

MODES=('slot','view','legacy','catalog')

@dataclass(frozen=True)
class CurrentSlotReceipt:
    owner:str
    generation:str
    context:str
    scope_version:str
    query:Query
    slot:SlotEvidence
    observations:tuple[EdgeRef,...]
    status:str
    complete_observation_slot:bool=True
    laws_evaluated:bool=False
    conditional_closure_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class ObservedSufficientRead:
    objective:str
    status:str
    reason:str
    owner:str
    generation:str
    context:str
    scope_version:str
    operator:str
    values:tuple
    observation:CurrentSlotReceipt|None
    conditional:Any
    conditional_attempted:bool
    conditional_qualified:bool
    preflight_work:int
    probe_work:int
    verification_work:int
    output_work:int
    conditional_work:int
    budget:int
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def work(self):return self.preflight_work+self.probe_work+self.verification_work+self.output_work+self.conditional_work


def _m(cap):return _Meter(CatalogBudget(max_work_units=cap))
def _fb(cap):return FactBudget(max_work_units=cap)

def _preflight(binding,world,task,m,mode):
    p=task.pin;q=task.query;_pin_current(binding,world,p,m)
    m.charge(4)
    if (not _text(p.scope_version) or any(c not in '0123456789abcdef' for c in p.catalog_digest)
            or not _text(q.subject) or not _text(q.predicate) or type(task.laws) is not tuple
            or len(task.laws)!=p.law_count or len(task.laws)>CatalogBudget().max_catalog_laws):raise _Invalid('bounded_current_request_or_declaration_shape')
    role_type,_=_local_component_types(world);role=_require_role(world.schema.get(q.predicate),q.predicate,role_type)
    if role is None or world.entities.get(q.subject)!=role.domain or role.functional is not True:raise _Invalid('single_answer_requires_current_functional_head')
    if mode!='catalog':
        # Bounded declaration shape/type/duplicate validation only. No raw
        # schema/fit/digest authorization or competitor inventory claim until
        # actual missing slot warrants complete conditional fallback.
        keys=set()
        for law in task.laws:
            d=_declare(law,binding.law_type,m);m.charge()
            if d.key in keys:raise _Invalid('duplicate_law_key')
            keys.add(d.key)
    return role


def _receipt(task,slot,group):
    p=task.pin
    return CurrentSlotReceipt(p.owner,p.generation,p.context,p.scope_version,task.query,slot,group,slot.status)


def _verify_slot(binding,world,task,slot,group,m):
    p=task.pin;q=task.query;_pin_current(binding,world,p,m);m.charge(3)
    role_type,fact_type=_local_component_types(world);role=_require_role(world.schema.get(q.predicate),q.predicate,role_type)
    if (role is None or role.functional is not True or world.entities.get(q.subject)!=role.domain
            or type(slot) is not SlotEvidence or type(group) is not tuple or len(group)>FactBudget().max_rows
            or slot.subject!=q.subject or slot.predicate!=q.predicate or slot.functional is not True
            or type(slot.edge_ids) is not tuple or len(slot.edge_ids)!=len(group)):
        raise _Invalid('observed_slot_shape')
    m.charge();rows=world.lookup(p.context,q.subject,q.predicate)
    if type(rows) is not tuple or len(rows)!=len(group):raise _Invalid('current_slot_cardinality')
    m.charge(2*len(rows));values=set();previous=None;nodes={q.subject}
    for row,ref,key in zip(rows,group,slot.edge_ids):
        if fact_type is not None and type(row) is not fact_type:raise NoncanonicalHKBComponent("nonexact_HKB_Fact_type")
        e=_edge(world,row,q.subject,q.predicate,p.context,p.scope_version,role)
        if type(ref) is not EdgeRef or ref!=e or key!=e.id or (previous is not None and previous>=key):raise _Invalid('current_observation_receipt_mismatch')
        previous=key;values.add(e.object);nodes.add(e.object)
        if len(nodes)>FactBudget().max_nodes:raise _Invalid('observation_node_limit')
    expected='missing' if not rows else 'conflict' if len(values)>1 else 'observed'
    if slot.status!=expected:raise _Invalid('current_slot_status_mismatch')
    return _receipt(task,slot,group)


def _slot_probe(binding,world,task,role,cap):
    p=task.pin;q=task.query;m=_m(cap);verify=None
    try:
        slot,group=_observe(world,p,FactOnlyQuery(q.subject,q.predicate,'observed_fact_only'),role,_fb(cap),m)
        verify=_m(cap-m.work);r=_verify_slot(binding,world,task,slot,group,verify)
        return r,'independent_current_direct_slot',m.work,verify.work
    except (_Limit,_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        return None,str(e),m.work,verify.work if verify else 0


def _eb(cap):
    return ExtractionBudget(max_work_units=cap,max_candidates=0,max_seeds=1,max_roles=1,max_role_checks=4,max_lookups=4,max_rows=FactBudget().max_rows,max_edges=FactBudget().max_rows,max_nodes=FactBudget().max_nodes)


def _project_view(task,req,view,verified,cap):
    # The existing current verifier proves a view's self-declared scope;
    # bind to the exact direct request and independently closed head slot.
    m=_m(cap)
    try:
        m.charge(12)
        if not verified.ok or not view.complete or not matches_direct_view_request(view,req,task.pin.scope_version) or len(view.slots)!=1:
            raise _Invalid('unqualified_or_foreign_direct_view')
        s=view.slots[0];group=view.edges;m.charge(1+len(group))
        if (s.subject,s.predicate,s.functional)!=(req.subjects[0],req.roles[0],True) or s.edge_ids!=tuple(e.id for e in group) or s.status not in ('observed','missing','conflict'):
            raise _Invalid('direct_view_projection_mismatch')
        return _receipt(task,s,group),'independent_current_direct_slot',m.work
    except (_Limit,_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return None,str(e),m.work


def _view_probe(world,task,cap,legacy):
    p=task.pin;q=task.query;req=GraphRequest(p.owner,p.generation,p.context,(q.predicate,),1,subjects=(q.subject,),expected_scope_version=p.scope_version)
    if legacy:
        from .pooled_stage_core import pooled_stage
        from .routing_mode import Mode
        stage,view=pooled_stage(world,p.owner,p.context,q,(),Mode.FAST,cap)
        work=stage.measured;verified=stage.verification
        if view is None or not verified.ok:return None,stage.refusal or verified.reason,work,0
        r,why,fee=_project_view(task,req,view,verified,cap-work);return r,why,work,fee
    role_type,fact_type=_local_component_types(world)
    view=extract_view(world,req,_eb(cap),owner=p.owner,expected_fact_type=fact_type,expected_role_type=role_type);work=view.cost.work_units
    if any(x in view.reason for x in ("nonexact_HKB_","noncanonical_HKB_","malformed_current_row_type")):return None,view.reason,work,0
    verified=verify_current_view(world,view,_eb(cap-work),owner=p.owner,expected_fact_type=fact_type,expected_role_type=role_type);vwork=verified.work_units
    r,why,fee=_project_view(task,req,view,verified,cap-work-vwork);return r,why,work,vwork+fee


def _catalog_probe(binding,world,task,cap):
    # Strong current catalog-first control: actual complete issuance + trusted
    # local independent observation replay, not redundant raw scan. Additional
    # catalog authority is intentionally not claimed by caller's new result.
    from .qualified_fact_read import read_qualified_fact
    p=task.pin;q=task.query;issued=issue_law_catalog(binding,world,task.laws,p,replace(CatalogBudget(),max_work_units=cap));work=issued.work_units
    if issued.catalog is None:return None,issued.reason,work,0
    r=read_qualified_fact(world,FactOnlyQuery(q.subject,q.predicate,'observed_fact_only'),catalog=issued.catalog,pin=p,total_work_units=cap-work,binding=binding,raw_audit=False)
    probe=work+r.diagnostic.work_units;verify=r.verification.work_units if r.verification is not None else 0
    if r.verification is None or not r.verification.ok:return None,r.reason,probe,verify
    return _receipt(task,r.diagnostic.slot,r.observations),'independent_current_direct_slot',probe,verify


def read_observed_sufficient(binding,world,task,*,owner:str,budget:int,mode='slot'):
    """Explicit detached ladder; nonfunctional/filtered/conflicting/truncated
    observations never trigger conditional fallback. Current missing only.
    """
    if type(task) is not ObservedSufficientTask or type(budget) is not int or not 0<=budget<=MAX_WORK or mode not in MODES:raise ValueError('explicit bounded observed-sufficient task')
    p=task.pin;q=task.query;pre=_m(budget);probe=verify=outwork=conditional_work=0;obs=cond=None;attempted=False;qualified=False
    def finish(status,reason,values=()):
        published_obs,published_cond=obs,cond;published_qualified=qualified
        if (published_obs is not None or published_cond is not None) and (not _binding_current(binding) or world.version!=p.generation or world.scope_versions.get(p.context,'')!=p.scope_version):
            status,reason,values='unqualified','final_current_pin_changed',();published_obs=published_cond=None;published_qualified=False
        r=ObservedSufficientRead(task.objective,status,reason,p.owner,p.generation,p.context,p.scope_version,mode,values,published_obs,published_cond,attempted,published_qualified,pre.work,probe,verify,outwork,conditional_work,budget)
        if r.work>budget:raise AssertionError('observed-sufficient pooled cap exceeded')
        return r
    try:
        pre.charge()
        if not _text(owner) or owner!=p.owner:raise _Invalid('foreign_caller_owner')
        role=_preflight(binding,world,task,pre,mode)
    except (_Limit,_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return finish('unqualified',str(e))
    remaining=budget-pre.work
    try:
        if mode=='slot':obs,why,probe,verify=_slot_probe(binding,world,task,role,remaining)
        elif mode=='catalog':obs,why,probe,verify=_catalog_probe(binding,world,task,remaining)
        else:obs,why,probe,verify=_view_probe(world,task,remaining,mode=='legacy')
    except (ValueError,TypeError,KeyError,AttributeError):
        # External phase fault without exact receipt; conservatively charge grant.
        probe=remaining;return finish('unqualified','direct_probe_fault')
    remaining-=probe+verify
    if obs is None:return finish('unqualified',why)
    fee=2+len(obs.observations)
    if fee>remaining:obs=None;return finish('unqualified','observed_output_budget')
    outwork+=fee;remaining-=fee
    if obs.status=='conflict':return finish('observed_conflict','verified_current_functional_conflict')
    if obs.status=='observed':
        values={x.object for x in obs.observations}
        if len(values)!=1:obs=None;return finish('unqualified','observed_single_answer_mismatch')
        return finish('observed_sufficient','verified_current_observed_answer',((next(iter(values)),'observed'),))
    if obs.status!='missing' or obs.observations or obs.slot.edge_ids:obs=None;return finish('unqualified','missing_gate_mismatch')
    # Only independently verified closed empty current slot may escalate.
    # Prepay bounded result shape and final one-value check before fallback.
    if remaining<3:return finish('unqualified','conditional_budget')
    outwork+=3;remaining-=3;attempted=True
    from .logical_orchestration import LogicalTask
    from .samecall_logical_reuse import orchestrate_reused
    try:
        t=LogicalTask(p,task.laws,q,'complete_conditional_closure','none');r=orchestrate_reused(binding,world,t,budget=remaining);conditional_work=r.work
    except (ValueError,TypeError,KeyError,AttributeError):
        conditional_work=remaining;return finish('unqualified','conditional_fallback_fault')
    if not r.primary_qualified:return finish('unqualified','conditional:'+r.reason)
    if r.status=='conflict' and not r.values:status='conditional_conflict'
    elif r.status=='unknown' and not r.values:status='conditional_unknown'
    elif r.status in ('conditional_derived','derived') and type(r.values) is tuple and len(r.values)==1 and r.values[0][1]=='conditional':status='conditional_derived'
    else:return finish('unqualified','conditional_single_answer_mismatch')
    cond=r;qualified=True
    return finish(status,r.reason,r.values)


def dispatch_observed_sufficient(world,intent,*,budget,cap,navigation,hkb_binding,audit_mode,build_mode):
    """Public same-call wrapper; no unqualified partial read is published."""
    p=intent.pin;owner,generation,context=p.owner,p.generation,p.context
    if navigation is not None or audit_mode!='metered' or build_mode!='exact':
        return CognitiveResult(OBJECTIVE,owner,generation,context,budget,cap,'refused','observed_sufficient_requires_direct_metered_request')
    r=read_observed_sufficient(hkb_binding,world,intent,owner=owner,budget=cap,mode='slot')
    if type(r) is not ObservedSufficientRead or type(r.work) is not int or not 0<=r.work<=cap:
        return CognitiveResult(OBJECTIVE,owner,generation,context,budget,cap,'refused','invalid_observed_sufficient_charge',relation_work=cap)
    if ((r.objective,r.owner,r.generation,r.context,r.scope_version,r.budget)!=(OBJECTIVE,owner,generation,context,p.scope_version,cap)
            or r.execution_permitted is not False or r.write_permitted is not False):
        return CognitiveResult(OBJECTIVE,owner,generation,context,budget,cap,'refused','foreign_observed_sufficient_result',relation_work=r.work)
    # The standalone diagnostic may retain a verified empty observation after
    # an unqualified fallback. Public failed/capped/stale/malformed intents
    # never publish partial result/view/receipt authority.
    if r.status=='unqualified':
        return CognitiveResult(OBJECTIVE,owner,generation,context,budget,cap,r.status,r.reason,relation_work=r.work)
    obs=r.observation
    if (type(obs) is not CurrentSlotReceipt or obs.complete_observation_slot is not True or obs.laws_evaluated is not False
            or obs.conditional_closure_qualified is not False or obs.execution_permitted is not False or obs.write_permitted is not False
            or type(obs.slot) is not SlotEvidence or type(obs.observations) is not tuple
            or (obs.slot.subject,obs.slot.predicate,obs.slot.functional,obs.slot.status)!=(intent.query.subject,intent.query.predicate,True,obs.status)
            or (obs.owner,obs.generation,obs.context,obs.scope_version,obs.query)!=(owner,generation,context,p.scope_version,intent.query)
            or not _binding_current(hkb_binding) or type(world) is not hkb_binding.map_type
            or world.version!=generation or world.scope_versions.get(context,'')!=p.scope_version):
        return CognitiveResult(OBJECTIVE,owner,generation,context,budget,cap,'refused','invalid_current_observation_result',relation_work=r.work)
    if r.status in ('observed_sufficient','observed_conflict'):
        valid=(not r.conditional_attempted and not r.conditional_qualified and r.conditional is None
               and ((r.status=='observed_sufficient' and obs.status=='observed' and type(r.values) is tuple
                     and len(r.values)==1 and type(r.values[0]) is tuple and len(r.values[0])==2 and r.values[0][1]=='observed')
                    or (r.status=='observed_conflict' and obs.status=='conflict' and r.values==())))
    elif r.status in ('conditional_derived','conditional_conflict','conditional_unknown'):
        from .logical_orchestration import LogicalRead
        valid=(obs.status=='missing' and not obs.observations and not obs.slot.edge_ids and r.conditional_attempted
               and r.conditional_qualified and type(r.conditional) is LogicalRead and r.conditional.primary_qualified
               and not r.conditional.execution_permitted and not r.conditional.write_permitted
               and r.values==r.conditional.values
               and ((r.status=='conditional_derived' and r.conditional.status in ('conditional_derived','derived')
                     and type(r.values) is tuple and len(r.values)==1 and type(r.values[0]) is tuple
                     and len(r.values[0])==2 and r.values[0][1]=='conditional')
                    or (r.status=='conditional_conflict' and r.conditional.status=='conflict' and r.values==())
                    or (r.status=='conditional_unknown' and r.conditional.status=='unknown' and r.values==())))
    else:valid=False
    if not valid:return CognitiveResult(OBJECTIVE,owner,generation,context,budget,cap,'refused','invalid_observed_sufficient_result_shape',relation_work=r.work)
    return CognitiveResult(OBJECTIVE,owner,generation,context,budget,cap,r.status,r.reason,r,
                           relation_work=r.work,cost_scope='pooled_explicit_observed_sufficient_else_conditional')
