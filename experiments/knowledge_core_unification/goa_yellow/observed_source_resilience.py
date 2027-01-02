"""Minimum deletion of existing source labels that breaks a full allocation.

Only conditional finite selected observed tuple and its current source-label
bipartite graph. No actual deletion, empirical independence or HKB truth.
"""
from dataclasses import dataclass
from collections import deque
from .observed_conjunctive import PatternBudget,PatternCost,_Meter,_Limit,_Invalid,_current
from .observed_distinct_sources import DistinctSourceIntent
from .observed_source_capacity import qualify_source_capacity,SourceCapacityResult
from .observed_source_stability import _support,_independent_support
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class SourceDeletionWitness:
    hall_atoms:tuple[int,...]
    neighborhood:tuple[str,...]
    removed_labels:tuple[str,...]

@dataclass(frozen=True)
class SourceResilienceResult:
    request:DistinctSourceIntent
    method:str
    status:str
    reason:str
    allocation:SourceCapacityResult|None
    minimum_removals:int|None
    guaranteed_safe_deletions:int|None
    witness:SourceDeletionWitness|None
    distinct_labels_considered:int
    independent_subsets_checked:int
    qualified:bool
    current_pin_verified:bool
    resilience_independently_verified:bool
    cost:PatternCost
    global_fact_completeness:bool=False
    logical_proof:bool=False
    empirical_independence:bool=False
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    deletion_permitted:bool=False
    @property
    def work_units(self):return self.cost.work_units

def _better(candidate,best):return best is None or candidate<best

def _incidence(groups,m,unit='index'):
    inventory={}
    for a,g in enumerate(groups):
        for label in g:
            m.pay(unit);inventory[label]=inventory.get(label,0)|(1<<a)
    return inventory

def _subset_bitset(groups,m):
    n=len(groups);labels={}
    for gset in groups:
        for g in gset:
            m.pay('index')
            if g not in labels:labels[g]=len(labels)
    W=max(1,(len(labels)+31)//32);masks=[]
    for gset in groups:
        bits=0
        for g in gset:
            m.pay('index',1+W);bits|=1<<labels[g]
        masks.append(bits)
    count=1<<n;m.pay('index',count);union=[0]*count;best=None
    for s in range(1,count):
        m.pay('join',2+2*W);b=s&-s;u=union[s^b]|masks[b.bit_length()-1];union[s]=u
        surplus=u.bit_count()-s.bit_count();candidate=(surplus,s)
        if _better(candidate,best):best=candidate
    return best

def _subset_incidence(groups,m):
    h={}
    for mask in _incidence(groups,m).values():
        m.pay('index');h[mask]=h.get(mask,0)+1
    best=None
    for s in range(1,1<<len(groups)):
        m.pay('join',1+len(h));surplus=sum(count for mask,count in h.items() if mask&s)-s.bit_count()
        candidate=(surplus,s)
        if _better(candidate,best):best=candidate
    return best

def _flow(groups,m,compress=True):
    """Fixed-root source→atom→label (class)→sink exact integer min cut."""
    n=len(groups);inventory=_incidence(groups,m);h={}
    if compress:
        for mask in inventory.values():m.pay('index');h[mask]=h.get(mask,0)+1
        classes=tuple(h.items())
    else:
        m.pay('index',len(inventory));classes=tuple((mask,1) for mask in inventory.values())
    inf=n+len(inventory)+1;best=None
    for root in range(n):
        N=n+len(classes)+2;source=N-2;sink=N-1
        m.pay('index',N);adj=[[] for _ in range(N)]
        def add(u,v,cap):
            m.pay('index',2);adj[u].append([v,len(adj[v]),cap]);adj[v].append([u,len(adj[u])-1,0])
        for a in range(n):add(source,a,inf if a==root else 1)
        for j,(mask,count) in enumerate(classes):
            vertex=n+j;bits=mask
            while bits:
                m.pay('index');b=bits&-bits;bits^=b;add(b.bit_length()-1,vertex,inf)
            add(vertex,sink,count)
        value=0
        while True:
            m.pay('join',N);level=[-1]*N;level[source]=0;q=deque((source,))
            while q:
                u=q.popleft();m.pay('join',1+len(adj[u]))
                for v,rev,c in adj[u]:
                    if c>0 and level[v]<0:level[v]=level[u]+1;q.append(v)
            if level[sink]<0:break
            m.pay('join',N);pos=[0]*N
            def dfs(u,cap):
                if u==sink:return cap
                while pos[u]<len(adj[u]):
                    m.pay('join');idx=pos[u];edge=adj[u][idx];v,rev,c=edge
                    if c>0 and level[v]==level[u]+1:
                        sent=dfs(v,min(cap,c))
                        if sent:
                            m.pay('join',2);edge[2]-=sent;adj[v][rev][2]+=sent;return sent
                    pos[u]+=1
                return 0
            while True:
                pushed=dfs(source,inf)
                if not pushed:break
                m.pay('join');value+=pushed
        # Exact finite residual cut; all source-side atom-neighbor edges
        # cross to source-side classes, else infinite cut exceeds finite.
        m.pay('join',n);s=sum(1<<a for a in range(n) if level[a]>=0)
        if not s>>root&1:raise _Invalid('forced_root_missing_in_cut')
        m.pay('join',len(classes));surplus=sum(count for mask,count in classes if mask&s)-s.bit_count()
        if value!=n+surplus:raise _Invalid('flow_residual_cut_value_mismatch')
        candidate=(surplus,s)
        if _better(candidate,best):best=candidate
    return best

def _independent_bound(groups,m):
    # Independent exact source incidence histogram and subset zeta:
    # N(S)=all labels - number whose complete incidence lies in complement.
    n=len(groups);size=1<<n;inventory=_incidence(groups,m,'independent_index')
    m.pay('independent_index',size+len(inventory));h=[0]*size
    for mask in inventory.values():h[mask]+=1
    total=len(inventory);full=size-1
    for a in range(n):
        bit=1<<a
        for s in range(size):
            m.pay('independent_join')
            if s&bit:h[s]+=h[s^bit]
    if h[full]!=total:raise _Invalid('independent_label_inventory_count_mismatch')
    best=None
    for s in range(1,size):
        m.pay('independent_join');candidate=(total-h[full^s]-s.bit_count(),s)
        if _better(candidate,best):best=candidate
    return best,total,size-1

def _witness(groups,mask,minimum,m):
    n=len(groups)
    if type(mask)is not int or not 1<=mask<(1<<n):raise _Invalid('invalid_hall_subset')
    m.pay('witness',n);atoms=tuple(a for a in range(n) if mask>>a&1);N=set()
    for a in atoms:
        m.pay('witness',len(groups[a]));N.update(groups[a])
    m.pay('witness',len(N)*(1+len(N).bit_length())+minimum)
    names=tuple(sorted(N));removed=names[:minimum]
    return SourceDeletionWitness(atoms,names,removed)

def _verify_witness(other,proof,minimum,total,m):
    n=len(other)
    if (type(proof)is not SourceDeletionWitness or type(minimum)is not int or not 0<=minimum<=total or
            type(proof.hall_atoms)is not tuple or not 1<=len(proof.hall_atoms)<=n or
            type(proof.neighborhood)is not tuple or len(proof.neighborhood)>total or
            type(proof.removed_labels)is not tuple or len(proof.removed_labels)!=minimum):
        raise _Invalid('invalid_deletion_witness_shape')
    m.pay('witness',len(proof.hall_atoms)+len(proof.neighborhood)+len(proof.removed_labels))
    if (any(type(a)is not int or not 0<=a<n for a in proof.hall_atoms) or
            len(set(proof.hall_atoms))!=len(proof.hall_atoms) or
            any(type(g)is not str for g in proof.neighborhood+proof.removed_labels)):
        raise _Invalid('invalid_deletion_witness_vertices')
    N=set()
    for a in proof.hall_atoms:
        m.pay('witness',len(other[a]));N.update(other[a])
    m.pay('witness',len(N)+len(proof.removed_labels))
    cut=set(proof.removed_labels)
    if len(proof.neighborhood)!=len(N) or set(proof.neighborhood)!=N or len(cut)!=minimum or not cut<=N:
        raise _Invalid('independent_hall_neighborhood_or_cut_mismatch')
    if len(N-cut)>=len(proof.hall_atoms) or minimum>0 and len(N)-len(proof.hall_atoms)+1!=minimum:
        raise _Invalid('deletion_not_a_minimum_hall_deficit')

def qualify_source_resilience(binding,w,request,*,budget,method='subset_bitset',limits=PatternBudget(),slot_intake='generic'):
    if type(slot_intake)is not str or slot_intake not in ('generic','compact_depth_one'):raise ValueError('explicit finite slot intake mode')
    if type(request)is not DistinctSourceIntent or type(limits)is not PatternBudget or type(method)is not str or method not in ('subset_bitset','subset_incidence','flow_classes','flow_scalar') or type(budget)is not int or not 0<=budget<=MAX_WORK:raise ValueError('explicit bounded observed source-deletion diagnostic required')
    i=request.pattern;m=_Meter(budget);reserve=False
    def finish(status,reason,base=None,minimum=None,proof=None,labels=0,subsets=0):
        nonlocal reserve
        current=False
        if reserve:m.cap+=4;m.pay('identity',4);reserve=False;current=_current(binding,w,i)
        if not current:
            status='deferred' if status=='deferred' else 'refused';base=None;minimum=None;proof=None;labels=0;subsets=0
        verified=current and status=='exact_source_label_resilience'
        qualified=verified or current and status=='unqualified_observed_pattern'
        if not qualified:base=None;minimum=None;proof=None;labels=0;subsets=0
        return SourceResilienceResult(request,method,status,reason,base,minimum,minimum-1 if verified and minimum>0 else None,proof,labels,subsets,qualified,current,verified,PatternCost(**m.c))
    try:
        m.pay('identity',4)
        if not _current(binding,w,i):return finish('refused','stale_or_unbound_scope')
        if m.rem<4:raise _Limit('final_pin_reserve')
        m.cap-=4;reserve=True
        base=qualify_source_capacity(binding,w,request,budget=m.rem,method='kuhn',limits=limits,slot_intake=slot_intake) if slot_intake!='generic' else qualify_source_capacity(binding,w,request,budget=m.rem,method='kuhn',limits=limits)
        for k,v in vars(base.cost).items():m.pay(k,v)
        if type(base)is not SourceCapacityResult or base.request!=request or not base.current_pin_verified:
            return finish('deferred' if base.status=='deferred' else 'refused','unqualified_current_capacity')
        if base.status=='unqualified_observed_pattern':return finish(base.status,base.reason,base)
        if not base.capacity_independently_verified:return finish(base.status,base.reason)
        groups=_support(request,base,m);other=_independent_support(request,base,m)
        m.pay('independent_index',sum(len(g) for g in other)+sum(len(ids) for g in other for ids in g.values()))
        if groups!=other:raise _Invalid('independent_complete_group_rows_mismatch')
        n=len(groups)
        if base.capacity<n:
            # Already no full injection. The certified equal-size cover
            # directly yields a deficient left subset, and zero is a trivial
            # global lower bound. This is not a negative HKB fact.
            m.pay('join',n+len(base.cover.atoms));A=set(base.cover.atoms)
            s=sum(1<<a for a in range(n) if a not in A)
            labels=len(_incidence(other,m,'independent_index'));proof=_witness(groups,s,0,m);_verify_witness(other,proof,0,labels,m)
            return finish('exact_source_label_resilience','already_no_full_injection',base,0,proof,labels,0)
        if method=='subset_bitset':surplus,s=_subset_bitset(groups,m)
        elif method=='subset_incidence':surplus,s=_subset_incidence(groups,m)
        else:surplus,s=_flow(groups,m,method=='flow_classes')
        independent,labels,subsets=_independent_bound(other,m)
        if surplus<0 or surplus!=independent[0]:raise _Invalid('independent_minimum_surplus_mismatch')
        proof=_witness(groups,s,surplus+1,m);_verify_witness(other,proof,surplus+1,labels,m)
        return finish('exact_source_label_resilience','conditional_minimum_existing_label_deletion_only',base,surplus+1,proof,labels,subsets)
    except _Limit as e:return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))
