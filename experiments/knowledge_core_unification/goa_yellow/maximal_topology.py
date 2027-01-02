"""Bounded maximal compatibility enumeration for the pinned HKB classifier.

Candidate cover: global identical proposition; one subject (all nonfunctional
rows, one value bucket per functional role); ordered A->B bundle plus each
unrestricted B choice; directed 3-cycle. Superset filtered by independent
current-row exact compatibility masks. Every returned clique locally audited;
completeness only after independent opposite candidate family traversal and
set equality. Duplicate observations retain distinct IDs. Not semantic proof.
"""
from bisect import bisect_left
from dataclasses import dataclass,replace
from typing import Any
try:
    from .grouped_fact_masks import _Budget,_Refuse,_pin
    from .proposition_diversity import _P,_actual_entries,CONTRACT
    from .operators import MAX_VERTICES,MAX_OUTPUT
except ImportError:
    from grouped_fact_masks import _Budget,_Refuse,_pin
    from proposition_diversity import _P,_actual_entries,CONTRACT
    from operators import MAX_VERTICES,MAX_OUTPUT

MODES=('hash_topology','sorted_topology')
ENTRY=8

class _Ledger:
    def __init__(self,budget,n):
        self.budget=budget;self.words=max(1,(n+63)//64);self.used=0;self.charges={}
    def channel(self,name):return _Channel(self,name)

class _Channel:
    def __init__(self,ledger,name):self.ledger=ledger;self.name=name
    @property
    def words(self):return self.ledger.words
    @property
    def work(self):return self.ledger.charges.get(self.name,0)
    def pay(self,s=0,b=0):
        cost=s+self.words*b
        if self.ledger.used+cost>self.ledger.budget:raise _Budget
        self.ledger.used+=cost;self.ledger.charges[self.name]=self.work+cost
    def need(self,condition,reason):
        if not condition:raise _Refuse(reason)

@dataclass(frozen=True)
class MaximalTopologyResult:
    owner: str
    generation: str
    scope: str
    scope_version: str
    mode: str
    status: str
    reason: str
    witnesses: tuple[tuple[str,...],...]
    production_complete: bool
    audit_complete: bool
    locally_verified: bool
    production_candidates: int
    audit_candidates: int
    verification: Any
    charges: tuple[tuple[str,int],...]
    budget: int
    output_limit: int
    compatibility_contract: str=CONTRACT
    epistemic_kind: str='maximal_compatibility_witnesses'
    @property
    def verification_work(self):return self.verification.work_units if self.verification is not None else 0
    @property
    def work(self):return self.verification_work+sum(x[1] for x in self.charges)
    @property
    def complete(self):return self.status=='complete' and self.production_complete and self.audit_complete and self.locally_verified

@dataclass(frozen=True)
class MaximalAudit:
    status: str
    reason: str
    checked: int
    complete: bool
    work: int
    compatibility_contract: str=CONTRACT
    @property
    def ok(self):return self.status=='verified'


def _canonical(entries,m):
    n=len(entries);m.pay(2+n*(3+max(1,n.bit_length())))
    es=tuple(sorted(entries,key=lambda e:e.id));m.pay(1+n)
    return es,tuple(e.id for e in es)


def _sorted_masks(tags,m):
    """Independent sorted group-mask inventory; input length explicitly bounded."""
    n=len(tags);m.pay(2+n*(3+max(1,n.bit_length())))
    ordered=sorted(tags);out={};last=None;mask=0
    for key,i in ordered:
        m.pay(2,2)
        if key!=last:
            if last is not None:out[last]=mask
            last=key;mask=0
        mask|=1<<i
    if last is not None:out[last]=mask
    return out


def _audit_rows(actual,m):
    """Exact current row algebra, independently sorted actual tag groups.

    Compatible = proposition OR same-source subject OR typed joins, minus
    functional cross-object mask and self. Unknown remains nonedge. No global
    graph constructor or semantic link invented; audit masks query-local.
    """
    tags=[]
    for i,e in enumerate(actual):
        m.pay(8);a,p,b=e.proposition;s=e.source
        tags.extend(((('P',a,p,b),i),(('S',s,a),i),(('I',s,b,e.target),i),(('O',s,a,e.domain),i)))
        if e.functional:tags.append((('F',a,p),i))
    groups=_sorted_masks(tags,m);rows=[]
    for i,e in enumerate(actual):
        m.pay(6,10);a,p,b=e.proposition;s=e.source;prop=groups['P',a,p,b]
        hard=(groups['F',a,p]&~prop) if e.functional else 0
        row=(prop|groups['S',s,a]|groups.get(('O',s,b,e.target),0)|groups.get(('I',s,a,e.domain),0))&~hard&~(1<<i)
        rows.append(row)
    m.pay(1+len(rows));return tuple(rows)


def _hash_tables(es,m):
    globalp={};base={};slots={};bundles={}
    for i,e in enumerate(es):
        m.pay(5,1);a,p,b=e.proposition;s=e.source;bit=1<<i;k=s,a
        m.pay(2,1);globalp[e.proposition]=globalp.get(e.proposition,0)|bit
        m.pay(2);base.setdefault(k,0)
        if e.functional:
            m.pay(3,1);values=slots.setdefault(k,{}).setdefault(p,{});values[b]=values.get(b,0)|bit
        else:m.pay(2,1);base[k]|=bit
        if a!=b:m.pay(3,1);bundles[s,a,b]=bundles.get((s,a,b),0)|bit
    return globalp,base,slots,bundles


def _sorted_tables(es,m):
    tags=[]
    for i,e in enumerate(es):
        m.pay(7);a,p,b=e.proposition;s=e.source
        tags.append((('P',a,p,b),i));tags.append((('S',s,a),i))
        tags.append((('F',s,a,p,b) if e.functional else ('U',s,a),i))
        if a!=b:tags.append((('B',s,a,b),i))
    groups=_sorted_masks(tags,m);globalp={};base={};slots={};bundles={}
    for key,mask in groups.items():
        m.pay(3);kind=key[0]
        if kind=='P':globalp[key[1:]]=mask
        elif kind=='S':base.setdefault(key[1:],0)
        elif kind=='U':base[key[1:]]=mask
        elif kind=='F':
            _,s,a,p,b=key;m.pay(2);slots.setdefault((s,a),{}).setdefault(p,{})[b]=mask
        else:bundles[key[1:]]=mask
    return globalp,base,slots,bundles


def _ordered_keys(table,m):
    n=len(table);m.pay(2+n*(2+max(1,n.bit_length())));return tuple(sorted(table))


def _choices(base,slots,m):
    ordered={}
    for key in base:
        m.pay(2);roles=slots.get(key,{})
        oo=[]
        for p in _ordered_keys(roles,m):
            vals=roles[p];keys=_ordered_keys(vals,m);m.pay(1+len(keys));oo.append(tuple(vals[b] for b in keys))
        m.pay(1+len(oo));ordered[key]=tuple(oo)
    return ordered


def _subject_masks(base,choices,m):
    # Lazy odometer, no materialized functional-choice Cartesian product.
    k=len(choices);m.pay(2+k);indices=[0]*k
    while True:
        m.pay(1+k,k);mask=base
        for i,j in enumerate(indices):mask|=choices[i][j]
        yield mask
        m.pay(1+k)
        i=k-1
        while i>=0:
            indices[i]+=1
            if indices[i]<len(choices[i]):break
            indices[i]=0;i-=1
        if i<0:return


def _subject_masks_recursive(base,choices,m):
    # Independent depth-first product traversal. No shared odometer state.
    def walk(i,mask):
        m.pay(1)
        if i==len(choices):yield mask;return
        for bucket in choices[i]:
            m.pay(1,1)
            yield from walk(i+1,mask|bucket)
    yield from walk(0,base)


def _candidates(es,m,hashed):
    if not es:
        m.pay(1);yield 0;return
    props,base,slots,bundles=(_hash_tables(es,m) if hashed else _sorted_tables(es,m))
    choices=_choices(base,slots,m)
    subject_masks=_subject_masks if hashed else _subject_masks_recursive
    for p in _ordered_keys(props,m):m.pay(1);yield props[p]
    for key in _ordered_keys(base,m):
        m.pay(1)
        yield from subject_masks(base[key],choices[key],m)
    arcs=[]
    for key in _ordered_keys(bundles,m):
        m.pay(3);s,a,b=key;target=s,b
        if target not in base:continue
        arcs.append(key)
        for mask in subject_masks(base[target],choices[target],m):
            m.pay(1,1);yield bundles[key]|mask
    if hashed:
        bysource={}
        for s,a in base:m.pay(3);bysource.setdefault(s,[]).append(a)
        index={};subjects={};out={};inc={}
        for s,values in bysource.items():
            k=len(values);m.pay(3+k*(4+max(1,k.bit_length())))
            ordered=tuple(sorted(values));subjects[s]=ordered;index[s]={a:i for i,a in enumerate(ordered)};out[s]=[0]*k;inc[s]=[0]*k
        for s,a,b in arcs:
            m.pay(2,4);ia=index[s][a];ib=index[s][b];out[s][ia]|=1<<ib;inc[s][ib]|=1<<ia
        for s,a,b in arcs:
            m.pay(3,5);ia=index[s][a];ib=index[s][b]
            if ia>=ib:continue
            mask=out[s][ib]&inc[s][ia]&~((1<<(ia+1))-1)
            while mask:
                m.pay(3,6);bit=mask&-mask;c=subjects[s][bit.bit_length()-1];mask^=bit
                yield bundles[s,a,b]|bundles[s,b,c]|bundles[s,c,a]
    else:
        out={};inc={}
        for s,a,b in arcs:m.pay(4);out.setdefault((s,a),set()).add(b);inc.setdefault((s,b),set()).add(a)
        for s,a,b in arcs:
            m.pay(4)
            if a>=b:continue
            left=out.get((s,b),());right=inc.get((s,a),())
            if len(left)>len(right):left,right=right,left
            k=len(left);m.pay(1+k*(2+max(1,k.bit_length())))
            for c in sorted(left):
                m.pay(2)
                if c>a and c in right:
                    m.pay(1,2);yield bundles[s,a,b]|bundles[s,b,c]|bundles[s,c,a]


def _maximal(mask,rows,m):
    n=len(rows);m.pay(2,4);allmask=(1<<n)-1
    m.need(type(mask) is int and 0<=mask<=allmask,'invalid_candidate_mask')
    todo=mask;extend=allmask&~mask
    while todo:
        m.pay(2,8);bit=todo&-todo;i=bit.bit_length()-1;todo^=bit
        # All pairwise compatibility checked (not just some common neighbor).
        m.need((mask^bit)&~rows[i]==0,'candidate_nonclique')
        extend&=rows[i]
    m.pay(1);return extend==0


def _materialize(mask,ids,accepted_masks,accepted_witnesses,accepted_set,m):
    # Prepay canonical ID output, sorted insertion and final result tuple
    # materialization. At any cutoff existing outputs remain locally audited.
    m.pay(1,1);k=mask.bit_count();n=len(accepted_masks);log=max(1,n.bit_length())
    m.pay(6+k+2*n+2*log,4*k+2*log+2)
    witness=[];todo=mask
    while todo:
        bit=todo&-todo;i=bit.bit_length()-1;todo^=bit;witness.append(ids[i])
    p=bisect_left(accepted_masks,mask)
    accepted_masks.insert(p,mask);accepted_witnesses.insert(p,tuple(witness));accepted_set.add(mask)


def maximal_compatibility_witnesses(world,view,verification_budget,*,owner:str,total_budget:int,output_limit:int=MAX_OUTPUT,mode='hash_topology',compatibility_contract=CONTRACT)->MaximalTopologyResult:
    if compatibility_contract!=CONTRACT:raise ValueError('unsupported compatibility contract')
    from .extraction import verify_current_view
    return _maximal_witnesses(world,view,verification_budget,owner,total_budget,output_limit,mode,verify_current_view)


def _maximal_witnesses(world,view,vb,owner,total_budget,limit,mode,verify_current_view):
    if mode not in MODES or type(total_budget) is not int or total_budget<0 or type(limit) is not int or not 1<=limit<=MAX_OUTPUT:raise ValueError('mode or budget or output limit')
    verified=None;ledger=None;entry=0;produced=audited=0;pc=ac=False;ready=False
    masks=[];witnesses=[];accepted=set();gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,reason,refuse=False):
        # Reserve dedicated final current pin before any work. The actual Map
        # is immutable, but partial outputs must still be current at handoff.
        if ledger is not None and ready and not refuse:
            ledger.budget+=8
            try:_pin(world,owner,gen,scope,sv,ledger.channel('final_pin'))
            except _Refuse as e:status='refused';reason=str(e);refuse=True
        charges=(('entry',entry),)+tuple(sorted(ledger.charges.items())) if ledger is not None else (('entry',entry),)
        return MaximalTopologyResult(owner,gen,scope,sv,mode,status,reason,() if refuse else tuple(witnesses),pc and not refuse,ac and not refuse,
                                     ready and not refuse,produced,audited,verified,charges,total_budget,limit)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    entry=ENTRY
    verified=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-entry)),owner=owner)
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
        rows=_audit_rows(actual,auditprep);_pin(world,owner,gen,scope,sv,auditprep);ready=True
    except _Budget:return finish('budget_exhausted','preparation_or_audit_budget')
    except _Refuse as e:return finish('refused',str(e),True)
    prod=ledger.channel('production');local=ledger.channel('local_audit');out=ledger.channel('output')
    try:
        for mask in _candidates(es,prod,mode=='hash_topology'):
            prod.pay(2,1);produced+=1
            if mask in accepted:continue
            if not _maximal(mask,rows,local):continue
            if len(masks)>=limit:return finish('output_limit','next_distinct_maximal_exceeds_limit')
            _materialize(mask,ids,masks,witnesses,accepted,out)
        pc=True
    except _Budget:return finish('budget_exhausted','production_or_local_audit_budget')
    except _Refuse as e:return finish('refused',str(e),True)
    auditgen=ledger.channel('audit_traversal');seen=set()
    try:
        # Second complete traversal independent candidate group construction.
        for mask in _candidates(actual,auditgen,mode!='hash_topology'):
            auditgen.pay(2,1);audited+=1
            if mask in seen:continue
            if not _maximal(mask,rows,auditgen):continue
            auditgen.pay(2,1);auditgen.need(mask in accepted,'independent_candidate_omission');seen.add(mask)
        auditgen.pay(2+len(seen)+len(accepted));auditgen.need(seen==accepted,'independent_candidate_extra')
        _pin(world,owner,gen,scope,sv,auditgen);ac=True
        return finish('complete','independent_exhaustive_candidate_set')
    except _Budget:return finish('audit_budget_exhausted','exhaustive_audit_budget')
    except _Refuse as e:return finish('refused',str(e),True)


def audit_maximal_compatibility(world,view,verification_budget,witnesses,*,owner:str,total_budget:int,claim_complete:bool=False,compatibility_contract=CONTRACT):
    if compatibility_contract!=CONTRACT:raise ValueError('unsupported compatibility contract')
    from .extraction import verify_current_view
    return _audit_maximal_compatibility(world,view,verification_budget,witnesses,owner,total_budget,claim_complete,verify_current_view)


def _audit_maximal_compatibility(world,view,vb,witnesses,owner,total_budget,claim_complete,verify):
    if type(total_budget) is not int or total_budget<0 or type(claim_complete) is not bool:raise ValueError('budget or complete flag')
    v=verify(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget)),owner=owner)
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return None,v,v.work_units
    ledger=_Ledger(total_budget-v.work_units,len(view.edges));m=ledger.channel('audit');checked=0
    def finish(status,reason,complete=False):return MaximalAudit(status,reason,checked,complete,ledger.used),v,v.work_units+ledger.used
    try:
        _pin(world,owner,view.generation,view.context,view.scope_version,m)
        actual,_=_actual_entries(world,view,m);actual,ids=_canonical(actual,m);rows=_audit_rows(actual,m)
        m.pay(3+2*len(ids));lookup={k:i for i,k in enumerate(ids)}
        m.need(type(witnesses) is tuple and len(witnesses)<=MAX_OUTPUT,'witnesses_shape');accepted=set()
        for witness in witnesses:
            m.pay(2);m.need(type(witness) is tuple and len(witness)<=len(ids),'witness_shape');mask=0;last=None
            for key in witness:
                m.pay(3,2);m.need(type(key) is str and (last is None or key>last) and key in lookup,'witness_order_or_foreign');mask|=1<<lookup[key];last=key
            m.pay(2,1);m.need(mask not in accepted,'duplicate_maximal_witness');m.need(_maximal(mask,rows,m),'nonmaximal_witness');accepted.add(mask);checked+=1
        if claim_complete:
            seen=set()
            for mask in _candidates(actual,m,False):
                m.pay(2,1)
                if mask in seen:continue
                if _maximal(mask,rows,m):
                    m.pay(2,1);m.need(mask in accepted,'omitted_maximal_clique');seen.add(mask)
            m.pay(2+len(seen)+len(accepted));m.need(seen==accepted,'extra_maximal_clique')
        _pin(world,owner,view.generation,view.context,view.scope_version,m)
        return finish('verified','current_maximal_compatibility',claim_complete)
    except _Budget:return finish('budget_exhausted','audit_budget')
    except _Refuse as e:return finish('refused',str(e))
