"""Exact query-local distinct-source compatibility utility.

HKB source is an observed independence-group label; utility is caller-chosen,
not empirical support. Across distinct sources the current compatibility rule
allows ONLY identical propositions. A multisource clique therefore has one
proposition, and max nonnegative distinct-source utility is a grouped maximum.
No HKB write or epistemic/native proof. Generic exact weighted clique controls
are included for comparison, not a second memory.
"""
from dataclasses import dataclass,replace
from typing import Any
try:
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin,_read
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .operators import MAX_VERTICES
except ImportError:
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin,_read
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from operators import MAX_VERTICES

COMPATIBILITY_CONTRACT="hkb-positive-cross-source-identical-proposition-v1"
MAX_UTILITY=1_000_000
MODES=('theorem','sorted_reference','greedy','group_cap','weighted_color')
ENTRY=8

@dataclass(frozen=True)
class _Entry:
    id: str
    proposition: tuple[str,str,str]
    source: str

@dataclass(frozen=True)
class SourceAudit:
    status: str
    reason: str
    work: int
    budget: int
    score: int|None=None
    exact_upper: int|None=None
    source_count: int=0
    candidate_propositions: int=0
    candidate_sources: int=0
    compatibility_contract: str=COMPATIBILITY_CONTRACT
    @property
    def ok(self):return self.status=='verified'

@dataclass(frozen=True)
class SourceDiverseResult:
    owner: str
    generation: str
    scope: str
    scope_version: str
    mode: str
    status: str
    reason: str
    witness: tuple[str,...]
    objective: int|None
    upper_bound: int|None
    verification: Any
    audit: SourceAudit|None
    graph_work: int
    preparation_work: int
    solver_work: int
    budget: int
    search_complete: bool=False
    epistemic_kind: str='source_diverse_compatibility_witness'
    compatibility_contract: str=COMPATIBILITY_CONTRACT
    @property
    def verification_work(self):return self.verification.work_units if self.verification is not None else 0
    @property
    def audit_work(self):return self.audit.work if self.audit is not None else 0
    @property
    def work(self):return self.verification_work+self.graph_work+self.preparation_work+self.solver_work+self.audit_work
    @property
    def ok(self):return self.status=='verified' and self.audit is not None and self.audit.ok
    @property
    def independently_optimal(self):return self.ok and self.objective==self.upper_bound


def _weights(utilities,entries,m):
    m.pay(4);m.need(type(utilities) is tuple and len(utilities)<=MAX_VERTICES,'bounded_utility_tuple')
    result={}
    for item in utilities:
        m.pay(6);m.need(type(item) is tuple and len(item)==2,'utility_pair')
        source,w=item
        m.need(type(source) is str and bool(source.strip()) and source not in result and
               type(w) is int and 0<=w<=MAX_UTILITY,'invalid_or_duplicate_utility')
        result[source]=w
    observed=set()
    for e in entries:
        m.pay(2);observed.add(e.source)
    m.pay(2+len(result)+len(observed));m.need(set(result)==observed,'utility_coverage')
    return result


def _hash_best(entries,weights,m):
    # One paid bounded group inventory, choosing least ID for each source.
    table={};scores={}
    for e in entries:
        m.pay(8);bucket=table.setdefault(e.proposition,{})
        old=bucket.get(e.source)
        if old is None:
            bucket[e.source]=e.id;scores[e.proposition]=scores.get(e.proposition,0)+weights[e.source]
        elif e.id<old:bucket[e.source]=e.id
    best=None;score=0
    for p,s in scores.items():
        m.pay(3)
        if s>score or (s==score and s>0 and (best is None or p<best)):
            best,score=p,s
    if best is None:return (),0,len(table)
    ids=[]
    for source,key in table[best].items():
        m.pay(2)
        if weights[source]>0:ids.append(key)
    m.pay(2+len(ids)*(2+max(1,len(ids).bit_length())))
    return tuple(sorted(ids)),score,len(table)


def _sort_best(entries,weights,m):
    # Independent ordered grouping; no proposition dictionary or source mask.
    n=len(entries);m.pay(2+n*(3+max(1,n.bit_length())))
    ordered=sorted(entries,key=lambda e:(e.proposition,e.source,e.id))
    best=();best_score=0;p=None;source=None;ids=[];score=0;props=0
    def commit(best,best_score):
        if score>best_score: # sorted proposition order resolves ties
            m.pay(1+len(ids));return tuple(ids),score
        return best,best_score
    for e in ordered:
        m.pay(6)
        if e.proposition!=p:
            best,best_score=commit(best,best_score)
            p=e.proposition;source=None;ids=[];score=0;props+=1
        if e.source!=source:
            source=e.source;w=weights[source]
            if w:score+=w;ids.append(e.id)
    best,best_score=commit(best,best_score)
    m.pay(2+len(best)*(2+max(1,len(best).bit_length())))
    return tuple(sorted(best)),best_score,props


def _weighted_control(graph,entries,weights,m,mode):
    # Exact reduction: remove duplicate-source vertices from any clique until
    # one representative per source remains (utility unchanged). Do NOT merge
    # vertices: their adjacency may differ. Restrict child candidates by group.
    n=graph.size;m.pay(3+n*(3+max(1,n.bit_length())))
    entries=tuple(sorted(entries,key=lambda e:e.id))
    m.need(tuple(e.id for e in entries)==graph.ids,'graph_id_alignment')
    group_ids={};group_weights=[];group_masks=[];gi=[];vv=[];degrees=[]
    p=0
    for i,e in enumerate(entries):
        m.pay(8,3)
        g=group_ids.get(e.source)
        if g is None:
            g=len(group_ids);group_ids[e.source]=g;group_weights.append(weights[e.source]);group_masks.append(0)
        group_masks[g]|=1<<i;gi.append(g);vv.append(group_weights[g]);degrees.append(graph.rows[i].bit_count())
        if vv[-1]>0:p|=1<<i
    best=0;score=0
    whole_budget=m.budget
    # Exact output escrow: retain an affordable witness at all cutoffs.
    if m.work+2>whole_budget:raise _Budget
    m.budget=whole_budget-2
    def vertices(mask):
        while mask:
            # Callers precharge extraction per iterated vertex before use.
            b=mask&-mask;yield b.bit_length()-1;mask^=b
    def scan(mask):
        upper=0;seen=0;chosen=None;rank=None
        while mask:
            m.pay(4,7);b=mask&-mask;i=b.bit_length()-1;mask^=b
            g=gi[i];bit=1<<g
            if not seen&bit:seen|=bit;upper+=vv[i]
            k=(vv[i],degrees[i],-i)
            if rank is None or k>rank:rank=k;chosen=i
        return upper,chosen
    def color(mask):
        total=0;remaining=mask
        while remaining:
            m.pay(2,1);available=remaining;maximum=0
            while available:
                m.pay(3,8);bit=available&-available;i=bit.bit_length()-1
                maximum=max(maximum,vv[i]);remaining^=bit
                # Nonadjacent in transformed graph, including same source.
                available&=~bit & ~(graph.rows[i]&~group_masks[gi[i]])
            total+=maximum
        return total
    def improve(r,s):
        nonlocal best,score
        if s>score:
            # Reserve materializing the new witness before replacing old one.
            m.pay(1,1);length=r.bit_count();out=2+length*(1+4*m.words)
            if m.work+out>whole_budget:raise _Budget
            best,score=r,s;m.budget=whole_budget-out
    def expand(mask,r,s):
        m.pay(2,1)
        if not mask:return
        cap,i=scan(mask)
        if s+cap<=score:return
        if mode=='weighted_color' and s+color(mask)<=score:return
        m.pay(2,5);bit=1<<i;nr=r|bit;ns=s+vv[i]
        improve(nr,ns)
        expand(mask&graph.rows[i]&~group_masks[gi[i]],nr,ns)
        expand(mask^bit,r,s)
    complete=False
    try:
        candidate=p;r=0;s=0
        while candidate:
            _,i=scan(candidate);m.pay(2,5);r|=1<<i;s+=vv[i]
            improve(r,s);candidate&=graph.rows[i]&~group_masks[gi[i]]
        if mode!='greedy':expand(p,0,0);complete=True
    except _Budget:pass
    # Escrow guarantees materialization even at cutoff.
    m.budget=whole_budget
    m.pay(2+best.bit_count(),4*best.bit_count())
    return tuple(graph.ids[i] for i in vertices(best)),score,complete


def _audit(world,view,utilities,witness,score,owner,budget,method,require_canonical):
    m=_Meter(budget,len(view.edges));n=len(view.edges)
    def fail(status,reason):return SourceAudit(status,reason,m.work,m.budget)
    try:
        _pin(world,owner,view.generation,view.context,view.scope_version,m)
        entries=[];byid={}
        # Independent reread of every current candidate, not just winner.
        for edge in view.edges:
            r,role=_read(world,edge.id,view.context,m)
            m.pay(7)
            m.need((r.subject,r.role,r.obj,r.scope,r.source,role.functional)==
                   (edge.subject,edge.predicate,edge.object,edge.context,edge.source,edge.functional) and
                   edge.version==view.generation and edge.scope_version==view.scope_version and
                   edge.status=='observation' and edge.polarity==1 and edge.id not in byid,'audit_current_ref')
            entry=_Entry(r.key,(r.subject,r.role,r.obj),r.source);entries.append(entry);byid[r.key]=entry
        weights=_weights(utilities,entries,m)
        # Opposite implementation from production. All candidate groups audited.
        expected,optimum,props=(_hash_best(entries,weights,m) if method=='sorted_reference' else _sort_best(entries,weights,m))
        m.pay(5)
        m.need(type(witness) is tuple and len(witness)<=n and type(score) is int and 0<=score<=optimum,'audit_claim_shape')
        seen=set();last=None;prop=None;actual=0
        for key in witness:
            m.pay(6)
            m.need(type(key) is str and (last is None or key>last) and key in byid,'audit_order_or_foreign')
            e=byid[key];last=key
            m.need(e.source not in seen and weights[e.source]>0,'duplicate_or_zero_source')
            m.need(prop is None or prop==e.proposition,'distinct_source_nonidentical_proposition')
            seen.add(e.source);prop=e.proposition;actual+=weights[e.source]
        m.pay(3+len(witness))
        m.need(actual==score and (not require_canonical or (witness==expected and score==optimum)),'audit_objective_or_optimum')
        _pin(world,owner,view.generation,view.context,view.scope_version,m)
        return SourceAudit('verified','all_current_candidate_groups',m.work,m.budget,actual,optimum,len(seen),props,len(weights))
    except _Budget:return fail('budget_exhausted','source_audit_budget')
    except _Refuse as e:return fail('refused',str(e))


def audit_reserve(n):
    return 128+n*(80+8*max(1,n.bit_length()))


def source_diverse_witness(world,view,verification_budget,utilities,*,owner:str,total_budget:int,mode='theorem',compatibility_contract=COMPATIBILITY_CONTRACT)->SourceDiverseResult:
    if compatibility_contract!=COMPATIBILITY_CONTRACT:raise ValueError('unsupported compatibility contract')
    from .extraction import verify_current_view
    return _source_diverse_witness(world,view,verification_budget,utilities,owner,total_budget,mode,verify_current_view)


def _source_diverse_witness(world,view,vb,utilities,owner,total_budget,mode,verify_current_view):
    if mode not in MODES or type(total_budget) is not int or total_budget<0:raise ValueError('mode or budget')
    verified=None;graph_work=0;prep=None;solve=None;audit=None;entry=0
    gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,reason,witness=(),score=None,upper=None,complete=False):
        return SourceDiverseResult(owner,gen,scope,sv,mode,status,reason,witness,score,upper,verified,audit,graph_work,
                                   entry+(prep.work if prep is not None else 0),solve.work if solve is not None else 0,total_budget,complete)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    entry=ENTRY
    verified=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-entry)),owner=owner)
    if not verified.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+verified.reason)
    remaining=total_budget-entry-verified.work_units;graph=None
    if mode not in ('theorem','sorted_reference'):
        if remaining<ENTRY_FEE:return finish('budget_exhausted','graph_entry_budget')
        rep,_=_from_verified_edges(world,view,owner,remaining);graph_work=rep.work
        if not rep.ok:return finish(rep.status,'graph:'+rep.reason)
        graph=rep.graph;remaining-=graph_work
    prep=_Meter(remaining,len(view.edges))
    try:
        _pin(world,owner,gen,scope,sv,prep)
        entries=[]
        for e in view.edges:
            prep.pay(4)
            prep.need(e.context==scope and e.version==gen and e.scope_version==sv and e.polarity==1 and e.status=='observation','current_edge_pin')
            entries.append(_Entry(e.id,(e.subject,e.predicate,e.object),e.source))
        weights=_weights(utilities,entries,prep)
    except _Budget:return finish('budget_exhausted','preparation_budget')
    except _Refuse as e:return finish('refused',str(e))
    remaining-=prep.work
    if mode in ('theorem','sorted_reference'):
        solve=_Meter(remaining,len(entries))
        try:
            witness,score,_=(_hash_best(entries,weights,solve) if mode=='theorem' else _sort_best(entries,weights,solve));complete=True
        except _Budget:return finish('budget_exhausted','source_grouping_budget')
    else:
        reserve=audit_reserve(len(entries))
        if remaining<reserve:return finish('budget_exhausted','audit_reserve')
        solve=_Meter(remaining-reserve,len(entries))
        try:witness,score,complete=_weighted_control(graph,entries,weights,solve,mode)
        except _Budget:return finish('budget_exhausted','solver_setup_or_output_budget')
    remaining-=solve.work
    audit=_audit(world,view,utilities,witness,score,owner,remaining,mode,mode in ('theorem','sorted_reference'))
    if not audit.ok:return finish(audit.status,audit.reason)
    # If an exhaustive generic solver disagrees with independently exact audit,
    # refuse rather than claim optimum. No fallback on a flawed solver result.
    if complete and score!=audit.exact_upper:return finish('refused','solver_optimum_disagreement')
    return finish('verified','source_diverse_compatibility',witness,score,audit.exact_upper,complete)


def audit_source_witness(world,view,verification_budget,utilities,witness,score,*,owner:str,total_budget:int,compatibility_contract=COMPATIBILITY_CONTRACT):
    """Re-authenticate complete view and all source groups for supplied claim.

    Returns (audit_or_none, actual verification receipt, total logical work).
    It independently establishes exact upper but accepts any valid lower
    witness (including nonoptimal); caller checks score==exact_upper.
    """
    if compatibility_contract!=COMPATIBILITY_CONTRACT:raise ValueError('unsupported compatibility contract')
    from .extraction import verify_current_view
    return _audit_source_witness(world,view,verification_budget,utilities,witness,score,owner,total_budget,verify_current_view)


def _audit_source_witness(world,view,vb,utilities,witness,score,owner,total_budget,verify):
    if type(total_budget) is not int or total_budget<0:raise ValueError('total budget')
    v=verify(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget)),owner=owner)
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return None,v,v.work_units
    a=_audit(world,view,utilities,witness,score,owner,total_budget-v.work_units,'theorem',False)
    return a,v,v.work_units+a.work
