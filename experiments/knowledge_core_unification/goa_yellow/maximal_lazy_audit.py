"""Lazy or amortized mask compilation for maximal topology current-row audit.

No upfront complete masks in lazy mode. Same exact pinned classifier; direct
actual-row summary proves pairwise compatibility and tests every outside row
for addability. Adaptive may compile exact independent audit masks when paid
lazy overhead covers exact compilation charge; no universal speed claim.
"""
from dataclasses import dataclass,replace
try:
    from .maximal_topology import (_Ledger,_canonical,_candidates,_materialize,_maximal,_audit_rows,
                                   MaximalTopologyResult,ENTRY,MODES,MAX_OUTPUT,MAX_VERTICES,CONTRACT)
    from .proposition_diversity import _P,_actual_entries
    from .grouped_fact_masks import _Budget,_Refuse,_pin
except ImportError:
    from maximal_topology import (_Ledger,_canonical,_candidates,_materialize,_maximal,_audit_rows,
                                  MaximalTopologyResult,ENTRY,MODES,MAX_OUTPUT,MAX_VERTICES,CONTRACT)
    from proposition_diversity import _P,_actual_entries
    from grouped_fact_masks import _Budget,_Refuse,_pin

@dataclass(frozen=True)
class LazyMaximalResult:
    enumeration: MaximalTopologyResult
    strategy: str
    lazy_checks: int
    compiled_checks: int
    switched: bool
    compilation_charge: int
    signed_excess: int
    @property
    def work(self):return self.enumeration.work
    @property
    def witnesses(self):return self.enumeration.witnesses
    @property
    def complete(self):return self.enumeration.complete
    @property
    def locally_verified(self):return self.enumeration.locally_verified
    @property
    def status(self):return self.enumeration.status


def _maximal_lazy(mask,actual,m):
    n=len(actual);m.pay(2,4);allmask=(1<<n)-1
    m.need(type(mask) is int and 0<=mask<=allmask,'invalid_candidate_mask')
    todo=mask;outside=allmask&~mask
    if not todo:return not outside
    sources=set();props=set();slots={};targets={}
    while todo:
        m.pay(8,4);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit;e=actual[i];a,p,b=e.proposition
        sources.add(e.source);props.add(e.proposition);targets.setdefault(a,set()).add(b)
        if e.functional:
            old=slots.get((a,p));m.need(old is None or old==b,'candidate_functional_clash');slots[a,p]=b
    m.pay(3)
    multi=len(sources)>1;single_prop=next(iter(props)) if len(props)==1 else None
    if multi:m.need(single_prop is not None,'candidate_multisource_nonidentical')
    else:
        m.need(len(targets)<=3,'candidate_subject_count');subjects=tuple(targets)
        for i,a in enumerate(subjects):
            for b in subjects[i+1:]:m.pay(3);m.need(targets[a]=={b} or targets[b]=={a},'candidate_missing_cross_subject_join')
    source=next(iter(sources))
    while outside:
        m.pay(4,4);bit=outside&-outside;i=bit.bit_length()-1;outside^=bit;e=actual[i];a,p,b=e.proposition
        if multi or e.source!=source:
            if single_prop==e.proposition:return False
            continue
        m.pay(2)
        if e.functional and (a,p) in slots and slots[a,p]!=b:continue
        can=True
        for other,objects in targets.items():
            m.pay(2)
            if other!=a and b!=other and objects!={a}:can=False;break
        if can:return False
    m.pay(1);return True


def compilation_charge(n,nf,words):
    tags=4*n+nf;L=max(1,tags.bit_length())
    return 3+n*(15+10*words)+tags*(5+L+2*words)


def compiled_check_charge(k,words):return 3+4*words+k*(2+8*words)

class _Strategy:
    def __init__(self,actual,ledger,strategy,m):
        self.actual=actual;self.ledger=ledger;self.strategy=strategy;self.rows=None;self.excess=0
        self.lazy_checks=0;self.compiled_checks=0;self.I=0
        if strategy=='adaptive':
            m.pay(16+len(actual));nf=sum(e.functional for e in actual)
            self.I=compilation_charge(len(actual),nf,ledger.words)
    def check(self,mask,m):
        if self.strategy=='lazy':
            m.pay(1);self.lazy_checks+=1;return _maximal_lazy(mask,self.actual,m)
        m.pay(5,1);k=mask.bit_count();cost=compiled_check_charge(k,self.ledger.words)
        if self.rows is None and self.excess>=self.I and self.ledger.budget-self.ledger.used>=self.I+cost:
            before=m.work;self.rows=_audit_rows(self.actual,m)
            if m.work-before!=self.I:raise AssertionError('compilation charge mismatch')
        if self.rows is not None:
            self.compiled_checks+=1;before=m.work;result=_maximal(mask,self.rows,m)
            if m.work-before!=cost:raise AssertionError('compiled check charge mismatch')
            return result
        before=m.work;self.lazy_checks+=1;result=_maximal_lazy(mask,self.actual,m)
        self.excess+=m.work-before-cost
        return result

def maximal_compatibility_witnesses_lazy(world,view,verification_budget,*,owner:str,total_budget:int,output_limit:int=MAX_OUTPUT,mode='hash_topology',strategy='lazy',compatibility_contract=CONTRACT)->LazyMaximalResult:
    if compatibility_contract!=CONTRACT:raise ValueError('unsupported compatibility contract')
    from .extraction import verify_current_view
    return _lazy_witnesses(world,view,verification_budget,owner,total_budget,output_limit,mode,strategy,verify_current_view)


def _lazy_witnesses(world,view,vb,owner,total_budget,limit,mode,strategy,verify_current_view):
    if mode not in MODES or strategy not in ('lazy','adaptive') or type(total_budget) is not int or total_budget<0 or type(limit) is not int or not 1<=limit<=MAX_OUTPUT:raise ValueError('mode or budget or output limit')
    verified=None;ledger=None;entry=0;produced=audited=0;pc=ac=False;ready=False;engine=None
    masks=[];witnesses=[];accepted=set();gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,reason,refuse=False):
        if ledger is not None and ready and not refuse:
            ledger.budget+=8
            try:_pin(world,owner,gen,scope,sv,ledger.channel('final_pin'))
            except _Refuse as e:status='refused';reason=str(e);refuse=True
        charges=(('entry',entry),)+tuple(sorted(ledger.charges.items())) if ledger is not None else (('entry',entry),)
        r=MaximalTopologyResult(owner,gen,scope,sv,mode,status,reason,() if refuse else tuple(witnesses),pc and not refuse,ac and not refuse,
                               ready and not refuse,produced,audited,verified,charges,total_budget,limit)
        return LazyMaximalResult(r,strategy,engine.lazy_checks if engine else 0,engine.compiled_checks if engine else 0,
                                 engine is not None and engine.rows is not None,engine.I if engine else 0,engine.excess if engine else 0)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    entry=ENTRY;verified=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-entry)),owner=owner)
    if not verified.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+verified.reason,True)
    remaining=total_budget-entry-verified.work_units
    if remaining<8:return finish('budget_exhausted','final_pin_reserve')
    ledger=_Ledger(remaining-8,len(view.edges));prep=ledger.channel('preparation');auditprep=ledger.channel('audit_preparation')
    try:
        _pin(world,owner,gen,scope,sv,prep);entries=[];role_cache={}
        for e in view.edges:
            prep.pay(6);role=role_cache.get(e.predicate)
            if role is None:prep.pay(4);role=world.schema.get(e.predicate);role_cache[e.predicate]=role
            prep.need(role is not None and role.functional==e.functional and e.context==scope and e.version==gen and e.scope_version==sv and e.polarity==1 and e.status=='observation','current_edge_pin')
            entries.append(_P(e.id,e.source,(e.subject,e.predicate,e.object),e.functional,role.domain,role.target))
        es,ids=_canonical(entries,prep)
        _pin(world,owner,gen,scope,sv,auditprep);actual,_=_actual_entries(world,view,auditprep);actual,aids=_canonical(actual,auditprep)
        auditprep.pay(2+len(ids));auditprep.need(ids==aids,'current_id_alignment')
        engine=_Strategy(actual,ledger,strategy,auditprep);_pin(world,owner,gen,scope,sv,auditprep);ready=True
    except _Budget:return finish('budget_exhausted','preparation_or_audit_budget')
    except _Refuse as e:return finish('refused',str(e),True)
    prod=ledger.channel('production');local=ledger.channel('local_audit');out=ledger.channel('output')
    try:
        for mask in _candidates(es,prod,mode=='hash_topology'):
            prod.pay(2,1);produced+=1
            if mask in accepted:continue
            if not engine.check(mask,local):continue
            if len(masks)>=limit:return finish('output_limit','next_distinct_maximal_exceeds_limit')
            _materialize(mask,ids,masks,witnesses,accepted,out)
        pc=True
    except _Budget:return finish('budget_exhausted','production_or_local_audit_budget')
    except _Refuse as e:return finish('refused',str(e),True)
    auditgen=ledger.channel('audit_traversal');seen=set()
    try:
        for mask in _candidates(actual,auditgen,mode!='hash_topology'):
            auditgen.pay(2,1);audited+=1
            if mask in seen:continue
            if not engine.check(mask,auditgen):continue
            auditgen.pay(2,1);auditgen.need(mask in accepted,'independent_candidate_omission');seen.add(mask)
        auditgen.pay(2+len(seen)+len(accepted));auditgen.need(seen==accepted,'independent_candidate_extra')
        _pin(world,owner,gen,scope,sv,auditgen);ac=True
        return finish('complete','independent_exhaustive_candidate_set')
    except _Budget:return finish('audit_budget_exhausted','exhaustive_audit_budget')
    except _Refuse as e:return finish('refused',str(e),True)
