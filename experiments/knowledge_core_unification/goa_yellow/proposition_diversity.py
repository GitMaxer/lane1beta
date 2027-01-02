"""Exact weighted distinct-proposition compatibility via subject topology.

Contract-specific: distinct sources can share only identical proposition;
within a source compatibility is same subject or typed endpoint join,
subject to functional different-value clash. Current verified typed endpoint
identity implies compatible type join. A multisubject clique has <=3 subjects;
the 3-subject case is a directed cycle of all-to bundles. This is a structural
caller-utility objective, not empirical corroboration, truth or reasoning proof.
"""
from dataclasses import dataclass,replace
from typing import Any
try:
    from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin,_read
    from .view_representation_selector import _from_verified_edges,ENTRY_FEE
    from .constructor_selector import build_selected_from_masks
    from .source_diversity import _Entry as _WeightedEntry,_weighted_control,MAX_UTILITY
    from .operators import MAX_VERTICES
except ImportError:
    from grouped_fact_masks import _Meter,_Budget,_Refuse,_pin,_read
    from view_representation_selector import _from_verified_edges,ENTRY_FEE
    from constructor_selector import build_selected_from_masks
    from source_diversity import _Entry as _WeightedEntry,_weighted_control,MAX_UTILITY
    from operators import MAX_VERTICES

CONTRACT='hkb-positive-cross-source-identity-same-source-typed-join-functional-v1'
MODES=('subject_topology','direct_topology','source_split','generic_weighted')
ENTRY=8

@dataclass(frozen=True)
class _P:
    id: str
    source: str
    proposition: tuple[str,str,str]
    functional: bool
    domain: str
    target: str

@dataclass(frozen=True)
class TopologyStats:
    retained_source_propositions: int
    duplicate_rows: int
    single_subjects: int
    directed_bundles: int
    pair_candidates: int
    triangle_candidates: int

@dataclass(frozen=True)
class PropositionAudit:
    status: str
    reason: str
    work: int
    score: int|None=None
    exact_upper: int|None=None
    stats: TopologyStats|None=None
    compatibility_contract: str=CONTRACT
    @property
    def ok(self):return self.status=='verified'

@dataclass(frozen=True)
class PropositionResult:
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
    audit: PropositionAudit|None
    graph_work: int
    preparation_work: int
    solver_work: int
    budget: int
    search_complete: bool=False
    epistemic_kind: str='proposition_diverse_compatibility_witness'
    compatibility_contract: str=CONTRACT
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
    weights={}
    for item in utilities:
        m.pay(8);m.need(type(item) is tuple and len(item)==2,'utility_pair')
        p,w=item;m.need(type(p) is tuple and len(p)==3 and all(type(x) is str and x.strip() for x in p) and p not in weights and
                         type(w) is int and 0<=w<=MAX_UTILITY,'invalid_or_duplicate_utility')
        weights[p]=w
    observed=set()
    for x in entries:m.pay(2);observed.add(x.proposition)
    m.pay(2+len(weights)+len(observed));m.need(set(weights)==observed,'utility_coverage')
    return weights


def _same_duplicate(a,b):
    return (a.source,a.proposition,a.functional,a.domain,a.target)==(b.source,b.proposition,b.functional,b.domain,b.target)


def _dedup_hash(entries,m):
    table={}
    for e in entries:
        m.pay(5);k=e.source,e.proposition;old=table.get(k)
        if old is not None:m.need(_same_duplicate(old,e),'duplicate_schema_mismatch')
        if old is None or e.id<old.id:table[k]=e
    m.pay(1+len(table));return tuple(table.values())


def _dedup_sorted(entries,m):
    n=len(entries);m.pay(2+n*(3+max(1,n.bit_length())))
    ordered=sorted(entries,key=lambda e:(e.source,e.proposition,e.id));out=[];last=None
    for e in ordered:
        m.pay(3)
        if last is None or (e.source,e.proposition)!=(last.source,last.proposition):out.append(e);last=e
        else:m.need(_same_duplicate(last,e),'duplicate_schema_mismatch')
    m.pay(1+len(out));return tuple(out)


def _rank(e,weights):return (-weights[e.proposition],e.proposition,e.id)


def _summaries_hash(entries,weights,m):
    reps=_dedup_hash(entries,m);singles={};functionals={};bundles={}
    # Each accumulator has score and actual representative IDs. No neighbor
    # graph or global source inventory is retained beyond this call.
    def add(table,k,e):
        m.pay(3);s,ls=table.setdefault(k,(0,[]));ls.append(e.id);table[k]=(s+weights[e.proposition],ls)
    for e in reps:
        m.pay(4);s,p,o=e.proposition
        if not weights[e.proposition]:continue
        if e.functional:
            m.pay(3);key=e.source,s,p;old=functionals.get(key)
            if old is None or _rank(e,weights)<_rank(old,weights):functionals[key]=e
        else:add(singles,(e.source,s),e)
        if s!=o:add(bundles,(e.source,s,o),e)
    for e in functionals.values():
        m.pay(1);add(singles,(e.source,e.proposition[0]),e)
    return singles,bundles,len(reps)


def _summaries_sorted(entries,weights,m):
    # Independent dedup and sorted functional-slot selection. No hashing of
    # original observation groups or hash-accumulator winner selection.
    reps=_dedup_sorted(entries,m);m.pay(2+len(reps))
    active=tuple(e for e in reps if weights[e.proposition]>0);n=len(active)
    m.pay(2+n*(5+max(1,n.bit_length())))
    bysubject=sorted(active,key=lambda e:(e.source,e.proposition[0],e.proposition[1],_rank(e,weights)))
    singles={};key=None;slot=None;ids=[];score=0
    for e in bysubject:
        m.pay(5);a,p,_=e.proposition;k=e.source,a
        if k!=key:
            if key is not None:singles[key]=(score,ids)
            key=k;slot=None;ids=[];score=0
        if not e.functional or slot!=p:
            score+=weights[e.proposition];ids.append(e.id)
        slot=p
    if key is not None:singles[key]=(score,ids)
    m.pay(2+n*(4+max(1,n.bit_length())))
    bybundle=sorted(active,key=lambda e:(e.source,e.proposition[0],e.proposition[2],e.proposition[1],e.id))
    bundles={};key=None;ids=[];score=0
    for e in bybundle:
        m.pay(4);a,_,b=e.proposition
        if a==b:continue
        k=e.source,a,b
        if k!=key:
            if key is not None:bundles[key]=(score,ids)
            key=k;ids=[];score=0
        score+=weights[e.proposition];ids.append(e.id)
    if key is not None:bundles[key]=(score,ids)
    return singles,bundles,len(reps)


def _topology(entries,weights,m,bitset):
    singles,bundles,reps=(_summaries_hash(entries,weights,m) if bitset else _summaries_sorted(entries,weights,m))
    bestscore=0;bestkey=None;bestparts=();pairs=triangles=0
    def consider(key,parts):
        nonlocal bestscore,bestkey,bestparts
        m.pay(3+len(parts));score=sum(x[0] for x in parts)
        if score>bestscore or (score==bestscore and score>0 and (bestkey is None or key<bestkey)):
            bestscore,bestkey,bestparts=score,key,parts
    for (src,a),part in singles.items():
        m.pay(1);consider((src,1,a,'',''),(part,))
    # Only arcs whose target has an observed positive proposition subject.
    # A missing/zero target contributes nothing beyond source single best.
    arcs=[]
    for (src,a,b),part in bundles.items():
        m.pay(3);target=singles.get((src,b))
        if target is not None:
            pairs+=1;consider((src,2,a,b,''),(part,target));arcs.append((src,a,b))
    if bitset:
        # Per-source subject coordinate system only; this is a transient
        # graph-index, not a 64D geometry or global memory.
        bysource={}
        for src,a in singles:
            m.pay(3);bysource.setdefault(src,[]).append(a)
        index={};subjects={};out={};inc={}
        for src,values in bysource.items():
            k=len(values);m.pay(3+k*(4+max(1,k.bit_length())))
            ordered=tuple(sorted(values));subjects[src]=ordered
            index[src]={a:i for i,a in enumerate(ordered)};out[src]=[0]*k;inc[src]=[0]*k
        for src,a,b in arcs:
            m.pay(2,4);ia=index[src][a];ib=index[src][b]
            out[src][ia]|=1<<ib;inc[src][ib]|=1<<ia
        for src,a,b in arcs:
            m.pay(3,5);ia=index[src][a];ib=index[src][b]
            if ia>=ib:continue
            # Canonical rotation: A least subject; both directed orientations.
            mask=out[src][ib]&inc[src][ia]&~((1<<(ia+1))-1)
            while mask:
                m.pay(3,4);bit=mask&-mask;c=subjects[src][bit.bit_length()-1];mask^=bit;triangles+=1
                consider((src,3,a,b,c),(bundles[src,a,b],bundles[src,b,c],bundles[src,c,a]))
    else:
        # Independent direct adjacency-list intersection, no bitset indexing.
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
                    triangles+=1;consider((src,3,a,b,c),(bundles[src,a,b],bundles[src,b,c],bundles[src,c,a]))
    n=sum(len(x[1]) for x in bestparts);m.pay(3+n*(3+max(1,n.bit_length())))
    witness=tuple(sorted(key for _,ids in bestparts for key in ids))
    stats=TopologyStats(reps,len(entries)-reps,len(singles),len(bundles),pairs,triangles)
    return witness,bestscore,stats


def _actual_entries(world,view,m):
    entries=[];byid={}
    for edge in view.edges:
        r,role=_read(world,edge.id,view.context,m);m.pay(8)
        m.need((r.subject,r.role,r.obj,r.scope,r.source,role.functional)==
               (edge.subject,edge.predicate,edge.object,edge.context,edge.source,edge.functional) and
               edge.version==view.generation and edge.scope_version==view.scope_version and edge.status=='observation' and edge.polarity==1 and edge.id not in byid,'audit_current_ref')
        e=_P(r.key,r.source,(r.subject,r.role,r.obj),role.functional,role.domain,role.target)
        entries.append(e);byid[e.id]=e
    return entries,byid


def _audit_prepare(world,view,utilities,owner,m,bitset):
    _pin(world,owner,view.generation,view.context,view.scope_version,m)
    entries,byid=_actual_entries(world,view,m);weights=_weights(utilities,entries,m)
    expected,optimum,stats=_topology(entries,weights,m,bitset)
    return byid,weights,expected,optimum,stats


def _audit_check(world,view,owner,data,witness,score,m,canonical):
    byid,weights,expected,optimum,stats=data
    m.pay(5);m.need(type(witness) is tuple and len(witness)<=len(byid) and type(score) is int and 0<=score<=optimum,'audit_claim_shape')
    seen=set();slots={};targets={};source=None;last=None;actual=0
    for key in witness:
        m.pay(9);m.need(type(key) is str and (last is None or key>last) and key in byid,'audit_order_or_foreign')
        e=byid[key];last=key;s,p,o=e.proposition
        m.need(e.proposition not in seen and weights[e.proposition]>0 and (source is None or source==e.source),'duplicate_zero_or_cross_source')
        seen.add(e.proposition);source=e.source;actual+=weights[e.proposition]
        if e.functional:
            old=slots.get((s,p));m.need(old is None or old==o,'functional_clash');slots[s,p]=o
        targets.setdefault(s,set()).add(o)
    m.pay(3);m.need(len(targets)<=3,'subject_count')
    subjects=tuple(targets)
    for i,a in enumerate(subjects):
        for b in subjects[i+1:]:
            m.pay(3);m.need(targets[a]=={b} or targets[b]=={a},'missing_cross_subject_join')
    m.pay(3+len(witness));m.need(actual==score and (not canonical or (witness==expected and score==optimum)),'audit_objective_or_optimum')
    _pin(world,owner,view.generation,view.context,view.scope_version,m)
    return PropositionAudit('verified','all_current_candidate_groups',m.work,actual,optimum,stats)


def _weighted_input(entries,weights,m):
    # Encode exact proposition tuple into a local integer-group token. The
    # generic weighted solver's group field is internal, not HKB source.
    groups={};group_weights={};items=[]
    for e in entries:
        m.pay(5);g=groups.get(e.proposition)
        if g is None:g=str(len(groups));groups[e.proposition]=g;group_weights[g]=weights[e.proposition]
        items.append(_WeightedEntry(e.id,e.proposition,g))
    return items,group_weights


def _within(a,b):
    sa,pa,oa=a.proposition;sb,pb,ob=b.proposition
    if sa==sb and pa==pb and a.functional and oa!=ob:return 2
    if sa==sb or (oa==sb and a.target==b.domain) or (ob==sa and b.target==a.domain):return 1
    return 0


def _split_control(entries,weights,m):
    reps=_dedup_hash(entries,m);sources={}
    for e in reps:
        m.pay(3)
        if weights[e.proposition]>0:sources.setdefault(e.source,[]).append(e)
    best=();score=0;complete=True
    m.pay(2+len(sources)*(3+max(1,len(sources).bit_length())))
    for src in sorted(sources):
        local=_Meter(m.budget-m.work,len(sources[src]))
        try:
            es=sources[src];n=len(es);local.pay(3+n*(4+max(1,n.bit_length())))
            es=tuple(sorted(es,key=lambda e:e.id));ids=tuple(e.id for e in es);rows=[0]*n;hard=[0]*n
            for i,a in enumerate(es):
                for j in range(i+1,n):
                    local.pay(1);kind=_within(a,es[j])
                    if kind:
                        local.pay(1,4);target=hard if kind==2 else rows;target[i]|=1<<j;target[j]|=1<<i
            local.pay(2+2*n);b=build_selected_from_masks(ids,tuple(rows),tuple(hard),budget=local.budget-local.work)
            local.pay(b.work)
            if not b.ok:complete=False;break
            items,gweights=_weighted_input(es,weights,local)
            witness,s,done=_weighted_control(b.graph,items,gweights,local,'weighted_color')
            if s>score:best,score=witness,s
            complete=complete and done
        except _Budget:complete=False;break
        finally:m.pay(local.work)
    return best,score,complete


def proposition_diverse_witness(world,view,verification_budget,utilities,*,owner:str,total_budget:int,mode='subject_topology',compatibility_contract=CONTRACT)->PropositionResult:
    if compatibility_contract!=CONTRACT:raise ValueError('unsupported compatibility contract')
    from .extraction import verify_current_view
    return _proposition_diverse_witness(world,view,verification_budget,utilities,owner,total_budget,mode,verify_current_view)


def _proposition_diverse_witness(world,view,vb,utilities,owner,total_budget,mode,verify_current_view):
    if mode not in MODES or type(total_budget) is not int or total_budget<0:raise ValueError('mode or budget')
    verified=None;graph_work=0;prep=None;solve=None;audit=None;entry=0
    gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,reason,witness=(),score=None,upper=None,complete=False):
        return PropositionResult(owner,gen,scope,sv,mode,status,reason,witness,score,upper,verified,audit,graph_work,
                                 entry+(prep.work if prep is not None else 0),solve.work if solve is not None else 0,total_budget,complete)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    entry=ENTRY
    verified=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-entry)),owner=owner)
    if not verified.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+verified.reason)
    remaining=total_budget-entry-verified.work_units;graph=None
    if mode=='generic_weighted':
        if remaining<ENTRY_FEE:return finish('budget_exhausted','graph_entry_budget')
        rep,_=_from_verified_edges(world,view,owner,remaining);graph_work=rep.work
        if not rep.ok:return finish(rep.status,'graph:'+rep.reason)
        graph=rep.graph;remaining-=graph_work
    prep=_Meter(remaining,len(view.edges));entries=[];role_cache={}
    try:
        _pin(world,owner,gen,scope,sv,prep)
        for e in view.edges:
            prep.pay(6);role=role_cache.get(e.predicate)
            if role is None:prep.pay(4);role=world.schema.get(e.predicate);role_cache[e.predicate]=role
            prep.need(role is not None and role.functional==e.functional and e.context==scope and e.version==gen and e.scope_version==sv and e.polarity==1 and e.status=='observation','current_edge_pin')
            entries.append(_P(e.id,e.source,(e.subject,e.predicate,e.object),e.functional,role.domain,role.target))
        weights=_weights(utilities,entries,prep)
    except _Budget:return finish('budget_exhausted','preparation_budget')
    except _Refuse as e:return finish('refused',str(e))
    remaining-=prep.work
    canonical=mode in ('subject_topology','direct_topology')
    if canonical:
        solve=_Meter(remaining,len(entries))
        try:witness,score,_=_topology(entries,weights,solve,mode=='subject_topology');complete=True
        except _Budget:return finish('budget_exhausted','topology_budget')
        except _Refuse as e:return finish('refused',str(e))
        remaining-=solve.work
        am=_Meter(remaining,len(entries))
        try:
            data=_audit_prepare(world,view,utilities,owner,am,mode=='direct_topology')
            audit=_audit_check(world,view,owner,data,witness,score,am,True)
        except _Budget:audit=PropositionAudit('budget_exhausted','audit_budget',am.work);return finish(audit.status,audit.reason)
        except _Refuse as e:audit=PropositionAudit('refused',str(e),am.work);return finish(audit.status,audit.reason)
    else:
        # Compute independent exact upper BEFORE generic search, but don't
        # give the solver that upper or incumbent. This avoids conservative
        # whole-topology audit reserve crippling the strong controls.
        am=_Meter(remaining,len(entries))
        try:data=_audit_prepare(world,view,utilities,owner,am,False)
        except _Budget:audit=PropositionAudit('budget_exhausted','audit_budget',am.work);return finish(audit.status,audit.reason)
        except _Refuse as e:audit=PropositionAudit('refused',str(e),am.work);return finish(audit.status,audit.reason)
        reserve=64+10*len(entries)
        left=remaining-am.work
        witness=();score=0;complete=False
        if left>=reserve:
            solve=_Meter(left-reserve,len(entries))
            try:
                if mode=='source_split':witness,score,complete=_split_control(entries,weights,solve)
                else:
                    items,gweights=_weighted_input(entries,weights,solve)
                    witness,score,complete=_weighted_control(graph,items,gweights,solve,'weighted_color')
            except _Budget:pass
            except _Refuse as e:audit=PropositionAudit('refused',str(e),am.work);return finish(audit.status,audit.reason)
        # The existing audit meter now respects actual remaining full cap.
        am.budget=remaining-(solve.work if solve is not None else 0)
        try:audit=_audit_check(world,view,owner,data,witness,score,am,False)
        except _Budget:audit=PropositionAudit('budget_exhausted','witness_audit_budget',am.work);return finish(audit.status,audit.reason)
        except _Refuse as e:audit=PropositionAudit('refused',str(e),am.work);return finish(audit.status,audit.reason)
    if complete and score!=audit.exact_upper:return finish('refused','solver_optimum_disagreement')
    return finish('verified','proposition_diverse_compatibility',witness,score,audit.exact_upper,complete)


def audit_proposition_witness(world,view,verification_budget,utilities,witness,score,*,owner:str,total_budget:int,compatibility_contract=CONTRACT):
    """Independent current full-view and exact topology upper audit.

    Returns (audit_or_none, actual verification, total work). Accepts a valid
    nonoptimal claimed lower witness; caller checks score==exact_upper.
    """
    if compatibility_contract!=CONTRACT:raise ValueError('unsupported compatibility contract')
    from .extraction import verify_current_view
    return _audit_proposition_witness(world,view,verification_budget,utilities,witness,score,owner,total_budget,verify_current_view)


def _audit_proposition_witness(world,view,vb,utilities,witness,score,owner,total_budget,verify):
    if type(total_budget) is not int or total_budget<0:raise ValueError('total budget')
    v=verify(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget)),owner=owner)
    if not v.ok or not view.complete or len(view.edges)>MAX_VERTICES:return None,v,v.work_units
    m=_Meter(total_budget-v.work_units,len(view.edges))
    try:
        data=_audit_prepare(world,view,utilities,owner,m,False)
        a=_audit_check(world,view,owner,data,witness,score,m,False)
    except _Budget:a=PropositionAudit('budget_exhausted','audit_budget',m.work)
    except _Refuse as e:a=PropositionAudit('refused',str(e),m.work)
    return a,v,v.work_units+a.work
