"""Exact caller-catalog-scoped recursive operator admission and routing.

Shape classification is authorization/eligibility only, never a semantic
answer. Full actual HKB preflight is paid once inside a single read call;
no user-supplied admission receipt or persistent authority cache is accepted.
The selected operator still checks its own grammar and independently verifies
current proof and closure under one pooled logical work cap.
"""
from dataclasses import dataclass,replace
from .recursive_reasoning import (RecursiveBudget,_Engine,_Stop,_Refuse,
                                  verify_recursive)
from .law_catalog import CatalogBudget
from .proofs import Query,MAX_WORK
from .linear_recursive import _Linear,verify_linear
from .regular_recursive import _Regular,verify_regular
from .left_regular import _Left,verify_left_regular

@dataclass(frozen=True)
class RecursiveAdmission:
    status:str
    reason:str
    kind:str
    pin:object
    query:Query
    selected_laws:tuple[str,...]
    recursive_roles:tuple[str,...]
    eligible:tuple[str,...]
    preferred:str|None
    work:int
    catalog_work:int
    semantic_result:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class PortfolioRead:
    status:str
    reason:str
    admission:RecursiveAdmission
    operator:str|None
    result:object|None
    read_work:int
    verification_work:int
    work:int
    complete:bool
    fallback_reason:str|None=None
    execution_permitted:bool=False
    write_permitted:bool=False

class _PaidEngine(_Engine):
    """Private same-call preflight reuse only. Not a transferable token."""
    def __init__(self,*args,**kw):super().__init__(*args,**kw);self._validated=False
    def preflight(self):
        if self._validated:
            # Same immutable actual Map/pin/query/laws object, no intervening
            # callback or external input. Charge re-entry; independent verifier
            # later performs a new full current HKB preflight.
            self.charge()
            if self.world.version!=self.pin.generation or self.world.scope_versions.get(self.pin.context,'')!=self.pin.scope_version:raise _Refuse('stale_snapshot')
            return
        super().preflight();self._validated=True

def _classify(e):
    status='refused';reason='';kind='unqualified';eligible=();preferred=None
    try:
        e.preflight();by=e.byhead;heads={h for h,ls in by.items() if ls};e.charge(len(by));h=e.q.predicate
        if not e.cycles:
            kind='acyclic_general';eligible=('generic',);preferred='generic';status='admitted';reason='no_relevant_recursive_SCC'
        else:
            # All declared reachable laws preflighted irrespective of guards;
            # body intensional positions determined from exact full closure.
            left=right=True;root_kind=e.world.entities[e.q.subject]
            for pred,ls in by.items():
                for l in ls:
                    e.charge(2+len(l.path));positions=[i for i,p in enumerate(l.path) if p in heads]
                    roles_nonfunctional=not any(e.world.schema[p].functional for p in (pred,*l.path))
                    if not roles_nonfunctional or (positions and positions!=[len(l.path)-1]):right=False
                    if (not roles_nonfunctional or (positions and positions!=[0]) or e.world.schema[pred].domain!=root_kind or
                            (positions and e.world.schema[l.path[0]].domain!=root_kind)):left=False
            narrow=False;hl=tuple(by[h]);e.charge(1+len(hl))
            if len(hl) in (1,2) and all(l.guard is None and len(l.path)==1 for l in hl):
                matches=0
                for f in hl:
                    e.charge();m=f.path[0];ml=tuple(by.get(m,()))
                    if m==h or len(ml)!=1 or ml[0].guard or len(ml[0].path)!=2:continue
                    adv=ml[0];a,b=adv.path
                    if a==h and b not in (h,m):edge=b
                    elif b==h and a not in (h,m):edge=a
                    else:continue
                    if by.get(edge):continue
                    extra=tuple(l for l in hl if l!=f)
                    if extra and extra[0].path!=(edge,):continue
                    e.charge(len(e.selected)+3)
                    if set(e.selected)!={f.key,adv.key,*[l.key for l in extra]}:continue
                    rs=[e.world.schema[p] for p in (h,m,edge)]
                    if any(r.functional or r.domain!=r.target or r.domain!=rs[0].domain for r in rs):continue
                    matches+=1
                narrow=matches==1
            eligible=tuple(x for x,ok in (('narrow',narrow),('left_global',left),('right_regular',right),('generic',True)) if ok)
            if narrow:kind='narrow_mutual';preferred='narrow'
            elif left and right:kind='both_regular';preferred='left_global'
            elif left:kind='left_regular';preferred='left_global'
            elif right:kind='right_regular';preferred='right_regular'
            else:kind='mixed_general';preferred='generic'
            status='admitted';reason='exact_relevant_grammar_eligibility'
    except _Stop as ex:status='deferred';reason=str(ex)
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:status='refused';reason=str(ex)
    return RecursiveAdmission(status,reason,kind,e.pin,e.q,tuple(e.selected),e.cycles,eligible,preferred,e.work,e.catalog_work)

def classify_recursive(binding,world,pin,query:Query,laws:tuple,*,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Standalone diagnostic eligibility only. Cannot be used as proof."""
    e=_PaidEngine(binding,world,pin,query,laws,budget,'delta',catalog_budget);return _classify(e)

def recursive_portfolio_read(binding,world,pin,query,laws,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),policy='fixed_eligible'):
    """Exact classifier + selected bounded read + independent full certificate.

    No fallback on semantic refusal, conflict, staleness or budget defer. An
    unexpected explicit grammar-ineligible selected operator may fall back
    to generic using only remaining work. `policy='generic'` is a charged
    admission-only control, not a bypass of actual HKB validation.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or policy not in ('fixed_eligible','generic'):raise ValueError('invalid portfolio cap/policy')
    rb=replace(budget,max_work_units=min(total_work_units,budget.max_work_units));e=_PaidEngine(binding,world,pin,query,laws,rb,'delta',catalog_budget)
    adm=_classify(e)
    if adm.status!='admitted':return PortfolioRead('hypothesis' if adm.status=='deferred' else 'refused',adm.reason,adm,None,None,e.work,0,e.work,False)
    operator='generic' if policy=='generic' else adm.preferred;fallback=None
    try:e.charge()
    except _Stop as ex:return PortfolioRead('hypothesis',str(ex),adm,operator,None,e.work,0,e.work,False)
    if operator=='generic':r=e.run()
    else:
        if operator=='narrow':s=_Linear(binding,world,pin,query,laws,rb,catalog_budget)
        elif operator=='left_global':s=_Left(binding,world,pin,query,laws,rb,catalog_budget,global_suffix=True)
        elif operator=='right_regular':s=_Regular(binding,world,pin,query,laws,rb,catalog_budget)
        else:raise ValueError('unexpected internal operator')
        # Never a user-supplied cached interpretation; same paid engine inside
        # this invocation, specialized preflight checks grammar independently.
        s.engine=e;r=s.run()
        if r.status=='ineligible':
            fallback=r.reason;operator='generic'
            try:e.charge()
            except _Stop as ex:return PortfolioRead('hypothesis',str(ex),adm,operator,None,e.work,0,e.work,False,fallback)
            r=e.run()
    if not r.complete:return PortfolioRead(r.status,r.reason,adm,operator,None,e.work,0,e.work,False,fallback)
    vb=replace(budget,max_work_units=min(total_work_units-e.work,budget.max_work_units))
    kw={'pin':pin,'query':query,'budget':vb,'catalog_budget':catalog_budget}
    if operator=='narrow':v=verify_linear(binding,world,laws,r,**kw)
    elif operator=='left_global':v=verify_left_regular(binding,world,laws,r,**kw)
    elif operator=='right_regular':v=verify_regular(binding,world,laws,r,**kw)
    else:v=verify_recursive(binding,world,laws,r,**kw,completeness_mode='closure')
    total=e.work+v.work
    if not v.ok:return PortfolioRead('hypothesis',v.reason,adm,operator,None,e.work,v.work,total,False,fallback)
    return PortfolioRead(r.status,v.reason,adm,operator,r,e.work,v.work,total,True,fallback)
