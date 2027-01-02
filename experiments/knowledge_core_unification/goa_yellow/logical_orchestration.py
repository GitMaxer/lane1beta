"""Static, bounded cognitive orchestration of caller-complete logical intent.

No learned activation, new memory or native action. Same-current actual HKB
catalog authorization precedes observation/flat/nested/recursive dispatch.
Conflict/unknown diagnostics are separately bounded hypotheses/questions;
never rewrite a verified primary or promote them into HKB facts.
"""
from dataclasses import dataclass,replace
try:
    from .law_catalog import CatalogPin,CatalogBudget,issue_law_catalog,verify_selection_scan
    from .hkb_direct import HKBReadBinding,_binding_current
    from .proofs import Query,Rule,reason,MAX_WORK
    from .fact_dispatch import FactOnlyQuery
    from .qualified_fact_read import read_qualified_fact
    from .path_extraction import PathPlan,PathSpec,PlanLimits,extract_path_view
    from .linear_path_extraction import linear_applicable,extract_linear_view
    from .path_plan_verify import verify_path_plan
    from .extraction import ExtractionBudget
    from .nested_reasoning import NestedBudget,nested_reason,verify_nested_witnesses
    from .nested_closure_verifier import verify_nested_closure
    from .recursive_reasoning import RecursiveBudget
    from .recursive_portfolio import recursive_portfolio_read
    from .repair_reasoning import RepairBudget,certified_repair_analysis
    from .nested_evidence_obligations import plan_nested_evidence
except ImportError:
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import CatalogPin,CatalogBudget,issue_law_catalog,verify_selection_scan
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import HKBReadBinding,_binding_current
    from experiments.knowledge_core_unification.goa_yellow.proofs import Query,Rule,reason,MAX_WORK
    from experiments.knowledge_core_unification.goa_yellow.fact_dispatch import FactOnlyQuery
    from experiments.knowledge_core_unification.goa_yellow.qualified_fact_read import read_qualified_fact
    from experiments.knowledge_core_unification.goa_yellow.path_extraction import PathPlan,PathSpec,PlanLimits,extract_path_view
    from experiments.knowledge_core_unification.goa_yellow.linear_path_extraction import linear_applicable,extract_linear_view
    from experiments.knowledge_core_unification.goa_yellow.path_plan_verify import verify_path_plan
    from experiments.knowledge_core_unification.goa_yellow.extraction import ExtractionBudget
    from experiments.knowledge_core_unification.goa_yellow.nested_reasoning import NestedBudget,nested_reason,verify_nested_witnesses
    from experiments.knowledge_core_unification.goa_yellow.nested_closure_verifier import verify_nested_closure
    from experiments.knowledge_core_unification.goa_yellow.recursive_reasoning import RecursiveBudget
    from experiments.knowledge_core_unification.goa_yellow.recursive_portfolio import recursive_portfolio_read
    from experiments.knowledge_core_unification.goa_yellow.repair_reasoning import RepairBudget,certified_repair_analysis
    from experiments.knowledge_core_unification.goa_yellow.nested_evidence_obligations import plan_nested_evidence

@dataclass(frozen=True)
class LogicalTask:
    pin:CatalogPin
    laws:tuple
    query:Query
    intent:str='complete_conditional_closure'
    diagnostics:str='none'
    def __post_init__(self):
        if type(self.pin) is not CatalogPin or type(self.laws) is not tuple or type(self.query) is not Query or self.query.object is not None or self.intent not in ('complete_conditional_closure','observed_fact_only') or self.diagnostics not in ('none','unknown','conflict','both'):
            raise ValueError('explicit current catalog/open typed task and diagnostic policy required')
        if self.intent=='observed_fact_only' and self.diagnostics!='none':raise ValueError('observation-only must not evaluate laws through diagnostics')

@dataclass(frozen=True)
class FlatCertificate:
    selection:object
    plan:object
    extraction:object
    verification:object
    proof:object
    values:tuple
    conflict_slots:tuple
    independent_set_checked:bool

@dataclass(frozen=True)
class Diagnostic:
    kind:str
    status:str
    reason:str
    result:object|None
    work:int
    hypothesis_only:bool=True
    write_permitted:bool=False
    execution_permitted:bool=False

@dataclass(frozen=True)
class LogicalRead:
    intent:str
    status:str
    reason:str
    operator:str
    values:tuple
    primary:object|None
    primary_qualified:bool
    diagnostic:Diagnostic|None
    admission_work:int
    primary_work:int
    diagnostic_work:int
    budget:int
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def work(self):return self.admission_work+self.primary_work+self.diagnostic_work

class _Stop(Exception):pass
class _Invalid(Exception):pass
class _Meter:
    def __init__(self,cap):self.cap=cap;self.work=0
    def pay(self,n=1):
        if n>self.cap-self.work:raise _Stop('work_limit')
        self.work+=n

def _eb(cap):return ExtractionBudget(max_work_units=cap,max_candidates=0,max_seeds=1,max_roles=64,max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=1024,max_nodes=512)

def _flat(binding,world,task,selection,laws,cap):
    p=task.pin;q=task.query;m=_Meter(cap);plan=ex=v=r=None
    def finish(status,why,vals=(),cert=None):return status,why,vals,cert,m.work
    try:
        m.pay(4+sum(3+len(x.path)+len(x.fit_versions)+int(x.guard is not None) for x in laws))
        specs=tuple(PathSpec.from_hkb(l) for l in laws);rules=tuple(Rule.from_hkb(world,l,q.subject) for l in laws)
        plan=PathPlan(p.owner,p.generation,p.context,q.subject,q.predicate,specs,p.scope_version)
        # Bounded deterministic exact transport, not routing based on truth.
        m.pay(2+len(specs));fn=extract_linear_view if linear_applicable(plan) else extract_path_view
        ex=fn(world,plan,_eb((cap-m.work)//2),owner=p.owner,limits=PlanLimits());m.pay(ex.work_units)
        if any(x in ex.status for x in ("nonexact_HKB_","noncanonical_HKB_","malformed_current_row_type")):
            return finish("unqualified","flat_noncanonical_local_component:"+ex.status)
        v=verify_path_plan(world,plan,ex,_eb(cap-m.work),owner=p.owner,expected_plan_digest=plan.digest,expected_laws=laws);m.pay(v.work_units)
        if not v.ok or not v.independently_closed or not ex.complete:return finish('unqualified','flat_current_closure:'+v.reason)
        r=reason(ex.view,q,rules,current_owner=p.owner,current_generation=p.generation,current_scope_version=p.scope_version,current_law_versions=world.scope_versions,budget=(cap-m.work)//2,force_rules=True,shared_prefix=True);m.pay(r.work)
        # Independent endpoint set calculation over the independently verified
        # complete current slot footprint. Path reason's legacy force_rules
        # mode gives derived witnesses only; preserve observed union here.
        m.pay(len(ex.view.slots)+len(ex.view.edges));slots={(s.subject,s.predicate):s for s in ex.view.slots};edges={e.id:e for e in ex.view.edges};conflicts=set()
        def observed(s,pred):
            m.pay();slot=slots.get((s,pred))
            if slot is None or slot.status=='truncated':raise _Invalid('omitted_current_flat_demand')
            if slot.status=='conflict':conflicts.add((s,pred));return set()
            m.pay(len(slot.edge_ids));return {edges[x].object for x in slot.edge_ids}
        direct=observed(q.subject,q.predicate);derived=set()
        if not conflicts:
            for law in laws:
                m.pay(1+len(law.path));front={q.subject}
                if law.guard and law.guard[1] not in observed(q.subject,law.guard[0]):continue
                for role in law.path:
                    nxt=set()
                    for entity in front:
                        refs=observed(entity,role);m.pay(len(refs));nxt.update(refs)
                    front=nxt
                    if not front:break
                m.pay(len(front));derived.update(front)
        both=direct|derived;m.pay(len(both)+len(r.witnesses))
        if world.schema[q.predicate].functional and len(both)>1:conflicts.add((q.subject,q.predicate))
        if conflicts:
            if r.status!='refused' or {(k.subject,k.predicate) for k in r.conflicts}!=conflicts:return finish('unqualified','flat_conflict_check_mismatch')
            cert=FlatCertificate(selection,plan,ex,v,r,(),tuple(sorted(conflicts)),True)
            return finish('conflict','independent_current_flat_conflict',(),cert)
        if r.status not in ('fact','derived','unknown') or not r.complete or {x.object for x in r.witnesses}!=derived:return finish('unqualified','flat_endpoint_check_mismatch')
        m.pay(len(both)*(1+len(both).bit_length()));vals=tuple((x,'observed' if x in direct else 'conditional') for x in sorted(both))
        if world.version!=p.generation:raise _Invalid('snapshot_changed')
        cert=FlatCertificate(selection,plan,ex,v,r,vals,(),True)
        return finish('unknown' if not vals else 'fact' if not derived-direct else 'conditional_derived','independent_current_flat_endpoint_union',vals,cert)
    except (_Stop,_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return finish('unqualified',str(e))


def _nested(world,task,selection,laws,cap):
    p=task.pin;q=task.query;work=0
    def done(status,why,vals=(),cert=None):return status,why,vals,cert,work
    def run(b):return nested_reason(world,q,laws,owner=p.owner,context=p.context,expected_generation=p.generation,expected_scope_version=p.scope_version,expected_law_digest=selection.law_digest,selection_digest=selection.selection_digest,budget=replace(NestedBudget(),max_work_units=min(b,NestedBudget().max_work_units)),shared_prefix=True)
    local=run(cap);work+=local.work
    if local.status in ('fact','conditional_derived','unknown') and local.complete:
        check=verify_nested_closure(world,local,laws,owner=p.owner,total_budget=cap-work,method='trie');work+=check.work
        if check.ok:
            fee=1+len(local.values)
            if fee>cap-work:return done('unqualified','output_materialization_budget')
            work+=fee;vals=tuple((x.object,x.status) for x in local.values)
            return done(local.status,'independent_nested_semantic_closure',vals,(selection,local,check))
        return done('unqualified',check.reason)
    if local.status=='refused' and local.reason=='functional_or_competing_path_conflict' and local.conflicts:
        # Positive witness DAG/current row validation plus repeat exact bounded
        # conflict path on same declaration set. No primary positive values.
        check=verify_nested_witnesses(world,local,laws,owner=p.owner,verification_budget=_eb(cap-work));work+=check.work
        if not check.ok:return done('unqualified','conflict_witness:'+check.reason)
        replay=run(cap-work);work+=replay.work
        if replay==local and replay.conflicts:return done('conflict','current_nested_conflict_replay',(),(selection,local,check,replay))
        return done('unqualified','conflict_replay_deferred')
    return done('unqualified',local.reason)


def _recursive(binding,world,task,cap):
    r=recursive_portfolio_read(binding,world,task.pin,task.query,task.laws,total_work_units=cap)
    if not r.complete or r.result is None:return 'unqualified',r.reason,(),None,r.work
    x=r.result;fee=len(x.values)*(1+len(x.values).bit_length())+1
    if fee>cap-r.work:return 'unqualified','output_materialization_budget',(),None,r.work
    vals=[]
    if r.operator=='generic':vals=[(v,'observed' if x.nodes[i].kind=='observed' else 'conditional') for v,i in x.values]
    else:
        for v in x.values:vals.append((v.object,'observed' if v.status=='observed' else 'conditional'))
    # Subsequent scalar normalization bounded by already returned shape; debit
    # explicit output traversal, otherwise do not expose primary.
    return x.status,'independent_recursive_portfolio',tuple(sorted(vals)),r,r.work+fee


def _fact(binding,world,task,catalog,cap,logical):
    q=FactOnlyQuery(task.query.subject,task.query.predicate,'observed_fact_only')
    r=read_qualified_fact(world,q,catalog=catalog,pin=task.pin,total_work_units=cap,binding=binding,laws=task.laws,raw_audit=True)
    if r.verification is None or not r.verification.ok:return 'unqualified',r.reason,(),None,r.work_units
    if logical and r.competing_law_keys:return 'unqualified','competing_laws_not_empty',(),None,r.work_units
    fee=1+len(r.observations)*(1+len(r.observations).bit_length())
    if fee>cap-r.work_units:return 'unqualified','output_materialization_budget',(),None,r.work_units
    if r.status=='observed_slot_conflict':return 'conflict','verified_current_observed_conflict',(),r,r.work_units+fee
    vals=tuple(sorted({(x.object,'observed') for x in r.observations}))
    status=('fact' if vals else 'unknown') if logical else r.status
    return status,'verified_current_observation_slot',vals,r,r.work_units+fee


def _questions(world,task,primary,operator,cap):
    """Current missing typed slots only, no guessed object/contact/support."""
    m=_Meter(cap);out=[]
    try:
        if operator=='flat':m.pay(len(primary.extraction.view.slots));keys=tuple((s.subject,s.predicate) for s in primary.extraction.view.slots if s.status=='missing')
        elif operator=='nested':m.pay(len(primary[1].view.slots));keys=tuple((s.subject,s.predicate) for s in primary[1].view.slots if s.status=='missing')
        elif operator=='recursive' and primary.operator=='generic':keys=primary.result.demand_keys;m.pay(len(keys))
        else:keys=((task.query.subject,task.query.predicate),);m.pay()
        for a,pred in keys:
            m.pay(3);role=world.schema[pred]
            if world.entities.get(a)!=role.domain:raise _Invalid('typed_question_mismatch')
            rows=world.lookup(task.pin.context,a,pred)
            if type(rows) is not tuple:raise _Invalid('invalid_current_slot')
            m.pay(len(rows))
            if not rows:out.append((a,pred,role.target,'request_current_observation_if_available'))
        m.pay(len(out)*(1+len(out).bit_length()))
        if world.version!=task.pin.generation:raise _Invalid('snapshot_changed')
        return Diagnostic('missing_slot_questions','qualified_current_demands','not_complete_evidence_plan_or_negative_fact',tuple(sorted(set(out))),m.work)
    except (_Stop,_Invalid,KeyError,ValueError,TypeError) as e:return Diagnostic('missing_slot_questions','deferred',str(e),None,m.work)


def orchestrate(binding,world,task,*,budget,policy='auto'):
    """Explicit static orchestration; policy overrides are exact controls.

    `cold_recursive` is an explicitly selected complete nonfunctional logical
    solver; `cold_nested` uses full authorized acyclic closure. No fallback on
    stale/invalid authority or unqualified producer. Diagnostics only use
    remaining budget after qualified primary. Every route is same-call.
    """
    if type(budget) is not int or not 0<=budget<=MAX_WORK or policy not in ('auto','cold_recursive','cold_nested','explicit_flat') or type(task) is not LogicalTask:raise ValueError('bounded logical intent')
    p=task.pin;q=task.query;ad=work=0;diag=None;operator='none';catalog=None;selection=None
    def finish(status,why,vals=(),primary=None):
        r=LogicalRead(task.intent,status,why,operator,vals,primary,primary is not None,diag,ad,work,diag.work if diag else 0,budget)
        if r.work>budget:raise AssertionError('logical pooled budget exceeded')
        return r
    if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(world) is not binding.map_type or p.generation!=world.version or p.scope_version!=world.scope_versions.get(p.context,''):return finish('unqualified','foreign_or_stale_snapshot')
    # Explicit recursive control can directly perform its own full catalog
    # verification. No observation-only mode is ever silently converted.
    if policy=='cold_recursive' and task.intent=='complete_conditional_closure':
        operator='recursive';status,why,vals,primary,work=_recursive(binding,world,task,budget)
    else:
        issued=issue_law_catalog(binding,world,task.laws,p,replace(CatalogBudget(),max_work_units=min(budget,CatalogBudget().max_work_units)));ad+=issued.work_units
        if issued.catalog is None:return finish('unqualified',issued.reason)
        catalog=issued.catalog
        if task.intent=='observed_fact_only':operator='observation';status,why,vals,primary,work=_fact(binding,world,task,catalog,budget-ad,False)
        else:
            selection=catalog.select(world,p,q.predicate,replace(CatalogBudget(),max_work_units=min(budget-ad,CatalogBudget().max_work_units)));ad+=selection.work_units
            if not selection.complete:
                if selection.reason!='reachable_law_cycle' or policy!='auto':return finish('unqualified',selection.reason)
                operator='recursive';status,why,vals,primary,work=_recursive(binding,world,task,budget-ad)
            else:
                v=verify_selection_scan(binding,world,task.laws,p,selection,expected_predicate=q.predicate,budget=replace(CatalogBudget(),max_work_units=min(budget-ad,CatalogBudget().max_work_units)));ad+=v.work_units
                if not v.ok:return finish('unqualified','catalog_selection:'+v.reason)
                fee=2+sum(3+len(x.path)+len(x.sources)+len(x.fit_versions)+int(x.guard is not None) for x in selection.declarations)+len(selection.dependency_roles)
                if fee>budget-ad:return finish('unqualified','catalog_materialization_budget')
                ad+=fee;selected=selection.materialize(binding)
                # No reachable laws means actual observed slot is exact full
                # authorized closure, without treating direct fact as shortcut
                # when even one competing declaration exists.
                if not selected and policy=='auto':operator='observation';status,why,vals,primary,work=_fact(binding,world,task,catalog,budget-ad,True)
                else:
                    flat=selection.dependency_depth<=1 and all(l.head==q.predicate and (l.guard is None or l.guard[0]!=q.predicate) for l in selected)
                    if policy=='explicit_flat' and not flat:return finish('unqualified','not_flat_eligible')
                    if selected and flat and policy in ('auto','explicit_flat'):
                        operator='flat';status,why,vals,primary,work=_flat(binding,world,task,selection,selected,budget-ad)
                    else:operator='nested';status,why,vals,primary,work=_nested(world,task,selection,selected,budget-ad)
    if primary is None:return finish(status,why)
    if world.version!=p.generation or world.scope_versions.get(p.context,'')!=p.scope_version:return finish('unqualified','snapshot_changed')
    room=budget-ad-work
    if task.intent=='complete_conditional_closure' and room>0:
        if status=='conflict' and task.diagnostics in ('conflict','both'):
            repair=certified_repair_analysis(binding,world,p,q,task.laws,total_work_units=room,shared=True,indexed=True,completeness_mode='partition')
            diag=Diagnostic('local_repair_hypotheses','qualified' if repair.complete else 'deferred',repair.reason,repair if repair.complete else None,repair.work)
        elif status=='unknown' and task.diagnostics in ('unknown','both'):
            # Exact typed missing-slot questions, not a purported complete
            # minimal AND/OR external evidence plan or fabricated observation.
            diag=_questions(world,task,primary,operator,room)
    if world.version!=p.generation:return finish('unqualified','snapshot_changed_after_diagnostic')
    return finish(status,why,vals,primary)
