"""Current finite right-regular missing-slot explanations (read-only).

Only an independently certified complete current product-state closure may
produce questions. Each empty *currently demanded* actual slot receives all
its scoped causes: observed accepting seed, an absent observed guard, or an
enabled extensional prefix blocked at an actually reached entity. A mismatch
of an observed functional guard is an inactive rule with current receipts,
not an absent slot or global logical negation. No proposed object, future
source, repair assertion, empirical support, execution or HKB write.
"""
from collections import defaultdict
from dataclasses import dataclass,replace
from .regular_recursive import (regular_recursive,verify_regular,RegularResult,
    ProductState,ObservedHop)
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .law_catalog import CatalogBudget
from .proofs import Query,Receipt,MAX_WORK
from .hkb_direct import HKBReadBinding,_binding_current

@dataclass(frozen=True)
class WhyNotBudget:
    max_questions:int=1024
    max_causes:int=8192
    max_inactive:int=4096
    max_prefix_entries:int=4096
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()) or self.max_questions>4096 or self.max_causes>32768 or self.max_inactive>16384 or self.max_prefix_entries>32768:
            raise ValueError('bounded why-not caps required')

@dataclass(frozen=True)
class MissingCause:
    state:ProductState
    kind:str # accepting_seed | missing_guard | extensional_prefix
    law:str|None
    position:int
    required_guard_value:str|None
    prefix:tuple[ObservedHop,...]
    # required_guard_value is an existing law constant, not an observation.

@dataclass(frozen=True)
class MissingQuestion:
    subject:str
    predicate:str
    domain:str
    target_type:str
    owner:str
    generation:str
    context:str
    scope_version:str
    causes:tuple[MissingCause,...]
    object:None=None
    epistemic_status:str='unknown_current_demanded_slot_empty'
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class InactiveGuard:
    state:ProductState
    law:str
    required_guard_value:str
    actual:ObservedHop
    epistemic_status:str='observed_guard_incompatible_with_declared_condition'
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class WhyNotResult:
    status:str
    reason:str
    pin:object
    query:Query
    target:str|None
    closure:RegularResult|None
    questions:tuple[MissingQuestion,...]
    inactive_guards:tuple[InactiveGuard,...]
    work:int
    closure_work:int
    current_verification_work:int
    attribution_work:int
    attribution_verification_work:int
    complete:bool
    episteme:str='current_closure_only_not_semantic_impossibility'
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

@dataclass(frozen=True)
class WhyNotVerification:
    ok:bool
    reason:str
    work:int

class _Meter:
    def __init__(self,cap):self.cap=cap;self.work=0
    def charge(self,n=1):
        if n>self.cap-self.work:raise _Stop('why_not_work_limit')
        self.work+=n

def _group(signatures,m,pin):
    index={}
    for s in signatures:
        m.charge();key=s.subject,s.predicate
        if key in index:raise _Refuse('duplicate_current_slot')
        rows={}
        for fid,v,src in s.rows:
            m.charge();rows.setdefault(v,[]).append(Receipt(fid,src,pin.generation,pin.scope_version))
        m.charge(len(rows));index[key]={v:tuple(rs) for v,rs in rows.items()}
    return index

def _key(c):return c.state.subject,c.state.predicate,c.kind,c.law or '',c.position,c.required_guard_value or ''
def _inactive_key(c):return c.state.subject,c.state.predicate,c.law

def _status(closure,target):
    if target is None:return 'unknown_questions_only' if not closure.values else 'current_answers_present'
    for v in closure.values:
        if v.object==target:return 'goal_already_in_current_closure'
    return 'target_absent_questions_only'

def _need_questions(status):return status in ('unknown_questions_only','target_absent_questions_only')

def _typed_target(binding,world,q,target,m):
    m.charge()
    if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(world) is not binding.map_type:raise _Refuse('actual_pinned_HKB_required')
    if type(q) is not Query or q.object is not None:raise _Refuse('open_typed_query_required')
    if target is not None:
        m.charge()
        if type(target) is not str or world.entities.get(target)!=world.schema[q.predicate].target:raise _Refuse('unknown_or_ill_typed_goal')

class _Planner:
    def __init__(self,world,closure,signatures,b,m,shared):
        self.w,self.r,self.b,self.m=world,closure,b,m
        self.index=_group(signatures,m,closure.pin);self.shared=shared;self.cache={};self.retained=0
        self.by=defaultdict(list)
        for p in closure.productions:m.charge();self.by[p.head].append(p)
        self.causes={};self.inactive=[];self.n=0
    def get(self,a,p):
        self.m.charge()
        if (a,p) not in self.index:raise _Refuse('missing_required_current_slot')
        return self.index[a,p]
    def missing(self,a,p,c):
        self.m.charge(1+len(c.prefix)+sum(len(h.receipts) for h in c.prefix))
        if self.n>=self.b.max_causes:raise _Stop('why_not_cause_limit')
        if (a,p) not in self.causes and len(self.causes)>=self.b.max_questions:raise _Stop('why_not_question_limit')
        by=self.causes.setdefault((a,p),{})
        k=_key(c)
        if k in by:raise _Refuse('duplicate_cause')
        by[k]=c;self.n+=1
    def stage(self,a,path,front):
        # Current actual stage prefix closures; repeated across current
        # product states, bounded local cache optional. Each recorded empty
        # slot retains actual ordered prefix witness; no invented endpoints.
        key=(a,path);self.m.charge()
        if self.shared and key in self.cache:return self.cache[key]
        nxt={};missing=[]
        pred=path[-1]
        for u,witness in front.items():
            vs=self.get(u,pred)
            if not vs:self.m.charge();missing.append((u,witness))
            for v,rs in vs.items():
                self.m.charge()
                if v not in nxt:
                    self.m.charge(1+len(witness));nxt[v]=witness+(ObservedHop(u,pred,v,rs),)
        miss=tuple(missing)
        if self.shared:
            cost=1+len(nxt)+len(miss);self.m.charge(cost)
            if cost<=self.b.max_prefix_entries-self.retained:
                self.cache[key]=nxt,miss;self.retained+=cost
        return nxt,miss
    def run(self):
        for link in self.r.tree:
            self.m.charge();x=link.state
            if not self.get(x.subject,x.predicate):
                self.missing(x.subject,x.predicate,MissingCause(x,'accepting_seed',None,-1,None,()))
            for p in self.by[x.predicate]:
                self.m.charge()
                if p.guard is not None:
                    gp,gv=p.guard;vs=self.get(x.subject,gp)
                    if not vs:
                        self.missing(x.subject,gp,MissingCause(x,'missing_guard',p.key,-1,gv,()));continue
                    if gv not in vs:
                        if len(vs)!=1:raise _Refuse('actual_guard_conflict')
                        if len(self.inactive)>=self.b.max_inactive:raise _Stop('why_not_inactive_limit')
                        v,=vs;self.m.charge(1+len(vs[v]));self.inactive.append(InactiveGuard(x,p.key,gv,ObservedHop(x.subject,gp,v,vs[v])));continue
                front={x.subject:()}
                for i,role in enumerate(p.prefix):
                    self.m.charge()
                    nxt,missing=self.stage(x.subject,p.prefix[:i+1],front)
                    for u,hs in missing:self.missing(u,role,MissingCause(x,'extensional_prefix',p.key,i,None,hs))
                    front=nxt
                    if not nxt:break
        q=[];self.m.charge(len(self.causes)*(1+len(self.causes).bit_length()))
        pin=self.r.pin
        for (u,p),causes in sorted(self.causes.items()):
            self.m.charge(1+len(causes)*(1+len(causes).bit_length()));role=self.w.schema[p]
            q.append(MissingQuestion(u,p,role.domain,role.target,pin.owner,pin.generation,pin.context,pin.scope_version,tuple(causes[k] for k in sorted(causes))))
        self.m.charge(len(self.inactive)*(1+len(self.inactive).bit_length()))
        return tuple(q),tuple(sorted(self.inactive,key=_inactive_key))

def _verify_attribution(world,closure,signatures,questions,inactive,b,m):
    # Independent set-only demand closure. Do not use planner cache or
    # producer prefix witnesses for completeness. Check all current demands.
    index=_group(signatures,m,closure.pin);pin=closure.pin;actual=set();expect_inactive={};by=defaultdict(list)
    for p in closure.productions:m.charge();by[p.head].append(p)
    def slot(a,p):
        m.charge()
        if (a,p) not in index:raise _Refuse('independent_slot_omitted')
        return index[a,p]
    def require(k):
        m.charge()
        if len(actual)>=b.max_causes:raise _Stop('independent_cause_limit')
        actual.add(k)
    for link in closure.tree:
        x=link.state;m.charge()
        if not slot(x.subject,x.predicate):
            require((x.subject,x.predicate,x.subject,x.predicate,'accepting_seed','',-1,''))
        for p in by[x.predicate]:
            m.charge()
            if p.guard:
                gp,gv=p.guard;vs=slot(x.subject,gp)
                if not vs:
                    require((x.subject,gp,x.subject,x.predicate,'missing_guard',p.key,-1,gv));continue
                if gv not in vs:
                    if len(vs)!=1:raise _Refuse('independent_guard_conflict')
                    if len(expect_inactive)>=b.max_inactive:raise _Stop('independent_inactive_limit')
                    v,=vs;m.charge(1+len(vs[v]))
                    expect_inactive[x.subject,x.predicate,p.key]=(gv,ObservedHop(x.subject,gp,v,vs[v]));continue
            front={x.subject}
            for i,role in enumerate(p.prefix):
                nxt=set();m.charge()
                for u in front:
                    vs=slot(u,role);m.charge(len(vs))
                    if not vs:require((u,role,x.subject,x.predicate,'extensional_prefix',p.key,i,''))
                    nxt.update(vs)
                front=nxt
                if not front:break
    if type(questions) is not tuple or type(inactive) is not tuple or len(questions)>b.max_questions or len(inactive)>b.max_inactive:raise _Refuse('invalid_explanation_shape')
    reported=set();got_slots=set();prods={p.key:p for p in closure.productions};m.charge(len(prods))
    previous=None
    for q in questions:
        m.charge()
        if type(q) is not MissingQuestion or type(q.subject) is not str or type(q.predicate) is not str or q.object is not None or q.execution_permitted is not False or q.write_permitted is not False or q.epistemic_status!='unknown_current_demanded_slot_empty' or (q.owner,q.generation,q.context,q.scope_version)!=(pin.owner,pin.generation,pin.context,pin.scope_version):
            raise _Refuse('invalid_question')
        k=q.subject,q.predicate
        if k in got_slots or previous is not None and k<=previous or slot(*k):raise _Refuse('nonempty_or_duplicate_question')
        got_slots.add(k);previous=k
        role=world.schema[q.predicate]
        if (q.domain,q.target_type)!=(role.domain,role.target) or world.entities.get(q.subject)!=role.domain or type(q.causes) is not tuple or not q.causes:raise _Refuse('ill_typed_question')
        prev=None
        for c in q.causes:
            m.charge()
            if type(c) is not MissingCause or type(c.state) is not ProductState or type(c.state.subject) is not str or type(c.state.predicate) is not str or type(c.kind) is not str or type(c.position) is not int or c.law is not None and type(c.law) is not str or c.required_guard_value is not None and type(c.required_guard_value) is not str:raise _Refuse('invalid_cause')
            ck=_key(c);full=k+ck
            if full not in actual or full in reported or prev is not None and ck<=prev:raise _Refuse('invalid_or_duplicate_cause')
            prev=ck;reported.add(full)
            if c.kind!='extensional_prefix':
                if c.prefix!=():raise _Refuse('unexpected_prefix')
                continue
            p=prods[c.law];current=c.state.subject
            if type(c.prefix) is not tuple or len(c.prefix)!=c.position:raise _Refuse('invalid_prefix_length')
            for pred,h in zip(p.prefix,c.prefix):
                m.charge(1+len(h.receipts))
                if type(h) is not ObservedHop or type(h.object) is not str or type(h.receipts) is not tuple or not all(type(r) is Receipt for r in h.receipts) or h.subject!=current or h.predicate!=pred or slot(current,pred).get(h.object)!=h.receipts:raise _Refuse('why_not_path_receipt_mismatch')
                current=h.object
            if current!=q.subject:raise _Refuse('why_not_blocked_endpoint_mismatch')
    if reported!=actual:raise _Refuse('incomplete_cause_frontier')
    # Every empty slot actually demanded by the independently verified
    # current regular read must have an explicit cause.
    m.charge(len(index)+len(got_slots))
    if got_slots!={k for k,vs in index.items() if not vs}:raise _Refuse('incomplete_current_empty_slot_census')
    got={};previous=None
    for z in inactive:
        m.charge()
        if type(z) is not InactiveGuard or type(z.state) is not ProductState or type(z.state.subject) is not str or type(z.state.predicate) is not str or type(z.law) is not str or type(z.required_guard_value) is not str or type(z.actual) is not ObservedHop or type(z.actual.receipts) is not tuple or not all(type(r) is Receipt for r in z.actual.receipts) or z.execution_permitted is not False or z.write_permitted is not False or z.epistemic_status!='observed_guard_incompatible_with_declared_condition':raise _Refuse('invalid_inactive_guard')
        key=_inactive_key(z)
        if key in got or previous is not None and key<=previous:raise _Refuse('duplicate_inactive_guard')
        previous=key;got[key]=(z.required_guard_value,z.actual)
    m.charge(len(got)+len(expect_inactive))
    if got!=expect_inactive:raise _Refuse('incomplete_inactive_guard_frontier')

def explain_right_why_not(binding,world,pin,query,laws,*,total_work_units,target=None,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),why_budget=WhyNotBudget(),shared=True):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(shared) is not bool:raise ValueError('bounded why-not total work required')
    pre=_Meter(total_work_units)
    try:_typed_target(binding,world,query,target,pre)
    except _Stop:return WhyNotResult('deferred','target_check_limit',pin,query,target,None,(),(),pre.work,0,0,0,0,False)
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return WhyNotResult('refused',str(ex),pin,query,target,None,(),(),pre.work,0,0,0,0,False)
    r=regular_recursive(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units-pre.work,budget.max_work_units)),catalog_budget=catalog_budget)
    rw=r.work;vw=pw=iw=0
    def out(status,reason,closure=None,q=(),ina=(),complete=False):
        result=WhyNotResult(status,reason,pin,query,target,closure,q,ina,pre.work+rw+vw+pw+iw,rw,vw,pre.work+pw,iw,complete)
        assert result.work<=total_work_units
        return result
    if not r.complete:return out(r.status,r.reason)
    v=verify_regular(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-pre.work-rw,budget.max_work_units)),catalog_budget=catalog_budget,capture_slots=True)
    vw=v.work
    if not v.ok or v.slot_signatures is None:return out('deferred',v.reason)
    remaining=total_work_units-pre.work-rw-vw
    m=_Meter(remaining);iv=None
    try:
        # Status check is metered too; no explanation returned when caller
        # already has one or more answers to its explicit goal.
        m.charge(1+len(r.values));status=_status(r,target)
        if not _need_questions(status):
            pw=m.work;return out(status,'actual_current_closure_contains_goal',r,complete=True)
        q,ina=_Planner(world,r,v.slot_signatures,why_budget,m,shared).run();pw=m.work
        iv=_Meter(remaining-pw);_verify_attribution(world,r,v.slot_signatures,q,ina,why_budget,iv);iw=iv.work
        return out(status,'exact_current_demanded_slot_explanations_not_possible_worlds',r,q,ina,True)
    except _Stop as ex:
        pw=m.work;iw=iv.work if iv is not None else 0;return out('deferred',str(ex))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
        pw=m.work;iw=iv.work if iv is not None else 0;return out('refused',str(ex))

def verify_right_why_not(binding,world,pin,query,laws,result,*,total_work_units,target=None,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),why_budget=WhyNotBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded why-not verification')
    m=_Meter(total_work_units);vw=0;iv=None
    try:
        m.charge()
        if type(result) is not WhyNotResult or result.complete is not True or result.pin!=pin or result.query!=query or result.target!=target or result.execution_permitted or result.write_permitted or result.hkb_support_qualified or result.episteme!='current_closure_only_not_semantic_impossibility':raise _Refuse('invalid_why_not_result')
        _typed_target(binding,world,query,target,m)
        v=verify_regular(binding,world,laws,result.closure,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-m.work,budget.max_work_units)),catalog_budget=catalog_budget,capture_slots=True);vw=v.work
        if not v.ok or v.slot_signatures is None:return WhyNotVerification(False,v.reason,m.work+vw)
        iv=_Meter(total_work_units-m.work-vw);iv.charge(1+len(result.closure.values))
        status=_status(result.closure,target)
        if status!=result.status:raise _Refuse('why_not_goal_status_mismatch')
        if _need_questions(status):_verify_attribution(world,result.closure,v.slot_signatures,result.questions,result.inactive_guards,why_budget,iv)
        elif result.questions or result.inactive_guards:raise _Refuse('unexpected_why_not_questions')
        return WhyNotVerification(True,'independent_current_closure_and_exact_cause_frontier',m.work+vw+iv.work)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
        return WhyNotVerification(False,str(ex),m.work+vw+(iv.work if iv else 0))
