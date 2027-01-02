"""Exact ordinary maximum compatibility-clique cardinality for current HKB.

Unlike distinct-source/proposition utility, every actual observation row counts,
including repeated observations. Grouping compresses computation only, never
cardinality or row provenance. Contract-specific subject topology; not a claim
of independent support, truth, or general graph maximum clique.
"""
from dataclasses import dataclass,replace
from typing import Any
try:
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from .proposition_diversity import _P,_same_duplicate,_actual_entries,CONTRACT
    from .operators import MAX_VERTICES
except ImportError:
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
    from proposition_diversity import _P,_same_duplicate,_actual_entries,CONTRACT
    from operators import MAX_VERTICES

MODES=('cardinality_topology','cardinality_direct')
ENTRY=8

@dataclass(frozen=True)
class _Group:
    entry: _P
    ids: tuple[str,...]

@dataclass(frozen=True)
class CardinalityStats:
    observation_rows: int
    source_proposition_groups: int
    compressed_duplicate_rows: int
    global_propositions: int
    multisource_propositions: int
    single_subjects: int
    directed_bundles: int
    pair_candidates: int
    triangle_candidates: int
    winning_kind: str

@dataclass(frozen=True)
class CardinalityAudit:
    status: str
    reason: str
    work: int
    cardinality: int|None=None
    exact_upper: int|None=None
    stats: CardinalityStats|None=None
    compatibility_contract: str=CONTRACT
    @property
    def ok(self):return self.status=='verified'

@dataclass(frozen=True)
class CardinalityResult:
    owner: str
    generation: str
    scope: str
    scope_version: str
    mode: str
    status: str
    reason: str
    witness: tuple[str,...]
    cardinality: int|None
    upper_bound: int|None
    verification: Any
    audit: CardinalityAudit|None
    preparation_work: int
    solver_work: int
    budget: int
    epistemic_kind: str='compatibility_cardinality_witness'
    compatibility_contract: str=CONTRACT
    @property
    def verification_work(self):return self.verification.work_units if self.verification is not None else 0
    @property
    def audit_work(self):return self.audit.work if self.audit is not None else 0
    @property
    def work(self):return self.verification_work+self.preparation_work+self.solver_work+self.audit_work
    @property
    def ok(self):return self.status=='verified' and self.audit is not None and self.audit.ok
    @property
    def independently_optimal(self):return self.ok and self.cardinality==self.upper_bound


def _groups_hash(entries,m):
    groups={}
    for e in entries:
        m.pay(5);k=e.source,e.proposition;old=groups.get(k)
        if old is None:groups[k]=(e,[e.id])
        else:
            m.need(_same_duplicate(old[0],e),'duplicate_schema_mismatch');old[1].append(e.id)
    result=[]
    for e,ids in groups.values():
        m.pay(2+len(ids));result.append(_Group(e,tuple(ids)))
    m.pay(1+len(result));return tuple(result)


def _groups_sorted(entries,m):
    n=len(entries);m.pay(2+n*(3+max(1,n.bit_length())))
    ordered=sorted(entries,key=lambda e:(e.source,e.proposition,e.id));groups=[];last=None;ids=[]
    for e in ordered:
        m.pay(3)
        if last is None or (e.source,e.proposition)!=(last.source,last.proposition):
            if last is not None:
                m.pay(2+len(ids));groups.append(_Group(last,tuple(ids)))
            last=e;ids=[e.id]
        else:
            m.need(_same_duplicate(last,e),'duplicate_schema_mismatch');ids.append(e.id)
    if last is not None:
        m.pay(2+len(ids));groups.append(_Group(last,tuple(ids)))
    m.pay(1+len(groups));return tuple(groups)


def _summaries_hash(entries,m):
    groups=_groups_hash(entries,m);singles={};functional={};bundles={};global_props={};source_counts={}
    def add(table,k,g):
        m.pay(3+len(g.ids));ls=table.setdefault(k,[]);ls.extend(g.ids)
    for g in groups:
        m.pay(6);e=g.entry;a,p,b=e.proposition
        add(global_props,e.proposition,g);source_counts[e.proposition]=source_counts.get(e.proposition,0)+1
        if e.functional:
            m.pay(3);k=e.source,a,p;old=functional.get(k)
            if old is None or (-len(g.ids),e.proposition)<(-len(old.ids),old.entry.proposition):functional[k]=g
        else:add(singles,(e.source,a),g)
        if a!=b:add(bundles,(e.source,a,b),g)
    for g in functional.values():m.pay(1);add(singles,(g.entry.source,g.entry.proposition[0]),g)
    multi=0
    for count in source_counts.values():m.pay(1);multi+=count>1
    return global_props,singles,bundles,len(groups),multi


def _summaries_sorted(entries,m):
    groups=_groups_sorted(entries,m);n=len(groups)
    m.pay(2+n*(4+max(1,n.bit_length())))
    ordered=sorted(groups,key=lambda g:(g.entry.proposition,g.entry.source));global_props={};key=None;ids=[];sources=0;multi=0
    for g in ordered:
        m.pay(4+len(g.ids));p=g.entry.proposition
        if p!=key:
            if key is not None:global_props[key]=ids;multi+=sources>1
            key=p;ids=[];sources=0
        ids.extend(g.ids);sources+=1
    if key is not None:global_props[key]=ids;multi+=sources>1
    m.pay(2+n*(5+max(1,n.bit_length())))
    ordered=sorted(groups,key=lambda g:(g.entry.source,g.entry.proposition[0],g.entry.proposition[1],-len(g.ids),g.entry.proposition));singles={};key=None;slot=None;ids=[]
    for g in ordered:
        m.pay(5);e=g.entry;a,p,_=e.proposition;k=e.source,a
        if k!=key:
            if key is not None:singles[key]=ids
            key=k;slot=None;ids=[]
        if not e.functional or slot!=p:
            m.pay(len(g.ids));ids.extend(g.ids)
        slot=p
    if key is not None:singles[key]=ids
    m.pay(2+n*(4+max(1,n.bit_length())))
    ordered=sorted(groups,key=lambda g:(g.entry.source,g.entry.proposition[0],g.entry.proposition[2],g.entry.proposition[1]));bundles={};key=None;ids=[]
    for g in ordered:
        m.pay(4);e=g.entry;a,_,b=e.proposition
        if a==b:continue
        k=e.source,a,b
        if k!=key:
            if key is not None:bundles[key]=ids
            key=k;ids=[]
        m.pay(len(g.ids));ids.extend(g.ids)
    if key is not None:bundles[key]=ids
    return global_props,singles,bundles,n,multi


def _topology(entries,m,bitset):
    global_props,singles,bundles,groups,multi=(_summaries_hash(entries,m) if bitset else _summaries_sorted(entries,m))
    best=0;key=None;parts=();pairs=triangles=0
    def consider(k,ps):
        nonlocal best,key,parts
        m.pay(3+len(ps));count=sum(len(p) for p in ps)
        if count>best or (count==best and count>0 and (key is None or k<key)):
            best,key,parts=count,k,ps
    for p,ls in global_props.items():m.pay(1);consider((0,p),(ls,))
    for (src,a),ls in singles.items():m.pay(1);consider((1,src,a),(ls,))
    arcs=[]
    for (src,a,b),ls in bundles.items():
        m.pay(3);target=singles.get((src,b))
        if target is not None:
            pairs+=1;consider((2,src,a,b),(ls,target));arcs.append((src,a,b))
    if bitset:
        bysource={}
        for src,a in singles:m.pay(3);bysource.setdefault(src,[]).append(a)
        index={};subjects={};out={};inc={}
        for src,values in bysource.items():
            k=len(values);m.pay(3+k*(4+max(1,k.bit_length())))
            ordered=tuple(sorted(values));subjects[src]=ordered;index[src]={a:i for i,a in enumerate(ordered)};out[src]=[0]*k;inc[src]=[0]*k
        for src,a,b in arcs:
            m.pay(2,4);ia=index[src][a];ib=index[src][b];out[src][ia]|=1<<ib;inc[src][ib]|=1<<ia
        for src,a,b in arcs:
            m.pay(3,5);ia=index[src][a];ib=index[src][b]
            if ia>=ib:continue
            mask=out[src][ib]&inc[src][ia]&~((1<<(ia+1))-1)
            while mask:
                m.pay(3,4);bit=mask&-mask;c=subjects[src][bit.bit_length()-1];mask^=bit;triangles+=1
                consider((3,src,a,b,c),(bundles[src,a,b],bundles[src,b,c],bundles[src,c,a]))
    else:
        out={};inc={}
        for src,a,b in arcs:
            m.pay(4);out.setdefault((src,a),set()).add(b);inc.setdefault((src,b),set()).add(a)
        for src,a,b in arcs:
            m.pay(4)
            if a>=b:continue
            left=out.get((src,b),());right=inc.get((src,a),())
            if len(left)>len(right):left,right=right,left
            for c in left:
                m.pay(2)
                if c>a and c in right:
                    triangles+=1;consider((3,src,a,b,c),(bundles[src,a,b],bundles[src,b,c],bundles[src,c,a]))
    m.pay(4+best*(3+max(1,best.bit_length())))
    witness=tuple(sorted(x for ls in parts for x in ls))
    stats=CardinalityStats(len(entries),groups,len(entries)-groups,len(global_props),multi,len(singles),len(bundles),pairs,triangles,
                           ('global_proposition','single_subject','directed_pair','directed_triangle')[key[0]] if key is not None else 'empty')
    return witness,best,stats


def _audit(world,view,owner,witness,count,m,bitset,canonical):
    _pin(world,owner,view.generation,view.context,view.scope_version,m)
    entries,byid=_actual_entries(world,view,m);expected,optimum,stats=_topology(entries,m,bitset)
    m.pay(5);m.need(type(witness) is tuple and len(witness)<=len(byid) and type(count) is int and count==len(witness)<=optimum,'audit_claim_shape')
    sources=set();props=set();slots={};targets={};last=None
    for k in witness:
        m.pay(7);m.need(type(k) is str and (last is None or k>last) and k in byid,'audit_order_or_foreign')
        e=byid[k];last=k;a,p,b=e.proposition;sources.add(e.source);props.add(e.proposition)
        if e.functional:
            sk=(a,p);old=slots.get(sk);m.need(old is None or old==b,'functional_clash');slots[sk]=b
        targets.setdefault(a,set()).add(b)
    m.pay(3)
    if len(sources)>1:m.need(len(props)==1,'multisource_nonidentical_proposition')
    else:
        m.need(len(targets)<=3,'subject_count');subjects=tuple(targets)
        for i,a in enumerate(subjects):
            for b in subjects[i+1:]:m.pay(3);m.need(targets[a]=={b} or targets[b]=={a},'missing_cross_subject_join')
    m.pay(3+len(witness));m.need(not canonical or (witness==expected and count==optimum),'audit_canonical_optimum')
    _pin(world,owner,view.generation,view.context,view.scope_version,m)
    return CardinalityAudit('verified','all_current_observation_rows',m.work,count,optimum,stats)


def cardinality_compatibility_witness(world,view,verification_budget,*,owner:str,total_budget:int,mode='cardinality_topology',compatibility_contract=CONTRACT)->CardinalityResult:
    if compatibility_contract!=CONTRACT:raise ValueError('unsupported compatibility contract')
    from .extraction import verify_current_view
    return _cardinality_witness(world,view,verification_budget,owner,total_budget,mode,verify_current_view)


def _cardinality_witness(world,view,vb,owner,total_budget,mode,verify_current_view):
    if mode not in MODES or type(total_budget) is not int or total_budget<0:raise ValueError('mode or budget')
    verified=None;prep=None;solve=None;audit=None;entry=0
    gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,reason,witness=(),count=None,upper=None):
        return CardinalityResult(owner,gen,scope,sv,mode,status,reason,witness,count,upper,verified,audit,
                                 entry+(prep.work if prep is not None else 0),solve.work if solve is not None else 0,total_budget)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    entry=ENTRY
    verified=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-entry)),owner=owner)
    if not verified.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+verified.reason)
    remaining=total_budget-entry-verified.work_units;prep=_Meter(remaining,len(view.edges));entries=[];role_cache={}
    try:
        _pin(world,owner,gen,scope,sv,prep)
        for e in view.edges:
            prep.pay(6);role=role_cache.get(e.predicate)
            if role is None:prep.pay(4);role=world.schema.get(e.predicate);role_cache[e.predicate]=role
            prep.need(role is not None and role.functional==e.functional and e.context==scope and e.version==gen and e.scope_version==sv and e.polarity==1 and e.status=='observation','current_edge_pin')
            entries.append(_P(e.id,e.source,(e.subject,e.predicate,e.object),e.functional,role.domain,role.target))
    except _Budget:return finish('budget_exhausted','preparation_budget')
    except _Refuse as e:return finish('refused',str(e))
    remaining-=prep.work;solve=_Meter(remaining,len(entries))
    try:witness,count,_=_topology(entries,solve,mode=='cardinality_topology')
    except _Budget:return finish('budget_exhausted','topology_budget')
    except _Refuse as e:return finish('refused',str(e))
    remaining-=solve.work;am=_Meter(remaining,len(entries))
    try:audit=_audit(world,view,owner,witness,count,am,mode=='cardinality_direct',True)
    except _Budget:audit=CardinalityAudit('budget_exhausted','audit_budget',am.work);return finish(audit.status,audit.reason)
    except _Refuse as e:audit=CardinalityAudit('refused',str(e),am.work);return finish(audit.status,audit.reason)
    return finish('verified','current_cardinality_compatibility',witness,count,audit.exact_upper)


def audit_cardinality_witness(world,view,verification_budget,witness,*,owner:str,total_budget:int,compatibility_contract=CONTRACT):
    if compatibility_contract!=CONTRACT:raise ValueError('unsupported compatibility contract')
    from .extraction import verify_current_view
    return _audit_cardinality_witness(world,view,verification_budget,witness,owner,total_budget,verify_current_view)


def _audit_cardinality_witness(world,view,vb,witness,owner,total_budget,verify):
    if type(total_budget) is not int or total_budget<0:raise ValueError('total budget')
    v=verify(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget)),owner=owner)
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return None,v,v.work_units
    m=_Meter(total_budget-v.work_units,len(view.edges))
    try:a=_audit(world,view,owner,witness,len(witness) if type(witness) is tuple else -1,m,False,False)
    except _Budget:a=CardinalityAudit('budget_exhausted','audit_budget',m.work)
    except _Refuse as e:a=CardinalityAudit('refused',str(e),m.work)
    return a,v,v.work_units+a.work
