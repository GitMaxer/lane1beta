"""Bounded component/functional-clash clique operators, detached.

A functional group is a tuple of object-value buckets of fact IDs. Different
buckets MUST be pairwise explicitly forbidden. Same-value duplicates may
coexist; the cap is maximum bucket size, not one. Metadata never authorizes
truth and is independently checked against the positive/forbidden graph.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

try:
    from .operators import (CompatibilityGraph, SearchResult, EnumerationResult,
                            MAX_OUTPUT, verify_search_result, verify_enumeration_result)
    from .hybrid_clique import _Work, _Cutoff, _vertices
except ImportError:
    from operators import (CompatibilityGraph, SearchResult, EnumerationResult,
                           MAX_OUTPUT, verify_search_result, verify_enumeration_result)
    from hybrid_clique import _Work, _Cutoff, _vertices

Group = tuple[tuple[str,...],...]
Groups = tuple[Group,...]


@dataclass(frozen=True)
class GroupExtraction:
    groups: Groups
    work: int
    budget: int
    complete: bool


def groups_from_current_fact_graph(world: Any, fact_graph: Any, budget: int) -> GroupExtraction:
    """Optional read-only adapter for an already qualified current FactGraph.

    The caller must have obtained a complete pair classification from HKB.
    These proposed groups are not a replacement for graph receipts. Solver
    validates all cross-bucket explicit forbidden pairs before using a cap.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("nonnegative group budget required")
    if (not fact_graph.complete or not isinstance(fact_graph.graph,CompatibilityGraph)
            or world.version != fact_graph.version
            or world.scope_versions.get(fact_graph.scope) != fact_graph.scope_version):
        raise ValueError("unqualified or stale fact graph")
    work=0
    slots={}
    for key in fact_graph.graph.ids:
        if work+2 > budget:
            return GroupExtraction((),work,budget,False)
        work+=2  # bounded record + role lookup
        f=world.records.get(key)
        if f is None or f.key!=key or f.scope!=fact_graph.scope or f.origin!="observation":
            raise ValueError("foreign/stale or non-observation fact")
        role=world.schema.get(f.role)
        if role is None or type(role.functional) is not bool:
            raise ValueError("missing/malformed role")
        if role.functional:
            slots.setdefault((f.scope,f.subject,f.role),{}).setdefault(f.obj,[]).append(key)
    # Materialize only bounded local ids. Charge sorting/tuple preparation.
    cost=len(fact_graph.graph.ids)*max(1,len(fact_graph.graph.ids).bit_length())
    if work+cost>budget:
        return GroupExtraction((),work,budget,False)
    work+=cost
    groups=tuple(tuple(tuple(sorted(bucket)) for _,bucket in sorted(values.items()))
                 for _,values in sorted(slots.items()) if len(values)>=2)
    if world.version!=fact_graph.version or world.scope_versions.get(fact_graph.scope)!=fact_graph.scope_version:
        raise ValueError("HKB changed during group extraction")
    return GroupExtraction(groups,work,budget,True)


@dataclass(frozen=True)
class LocalBound:
    vertices: tuple[str,...]
    colors: tuple[tuple[str,...],...] = ()
    group_upper: int | None = None
    searched_upper: int | None = None

    @property
    def certificate_upper(self):
        return min(len(self.vertices), len(self.colors) if self.colors else len(self.vertices),
                   self.group_upper if self.group_upper is not None else len(self.vertices))

    @property
    def algorithm_upper(self):
        return min(self.certificate_upper,
                   self.searched_upper if self.searched_upper is not None else len(self.vertices))


@dataclass(frozen=True)
class ComponentResult:
    search: SearchResult
    bounds: tuple[LocalBound,...]
    verified_groups: Groups
    partition_complete: bool
    independent_upper: int
    preprocessing_work: int

    @property
    def independently_certified(self):
        return self.independent_upper == len(self.search.witness)


@dataclass(frozen=True)
class ComponentEnumeration:
    result: EnumerationResult
    components: tuple[tuple[str,...],...]
    partition_complete: bool
    preprocessing_work: int


def _ids(graph,mask):
    return tuple(graph.ids[v] for v in _vertices(mask))


def _partition(graph,meter):
    """Complete positive-edge connected components, or throw before usable."""
    remaining=graph.all_vertices
    out=[]
    while remaining:
        meter.pay(1,4)
        seed=remaining & -remaining
        pending=seed
        component=0
        remaining ^= seed
        while pending:
            meter.pay(1,9)
            bit=pending & -pending
            pending ^= bit
            v=bit.bit_length()-1
            component |= bit
            neighbors=graph.rows[v]&remaining
            pending |= neighbors
            remaining &= ~neighbors
        out.append(component)
    meter.pay(len(out)*max(1,len(out).bit_length()),len(out))
    return sorted(out,key=lambda x:(-x.bit_count(),x.bit_length(),x))


def _group_masks(graph,groups,meter):
    """Strict bounded shape/membership and explicit forbidden-pair checks."""
    if type(groups) is not tuple or len(groups)>graph.size:
        raise ValueError("bounded immutable group tuple required")
    meter.pay(graph.size)
    lookup={x:i for i,x in enumerate(graph.ids)}
    all_used=0
    checked=[]
    for group in groups:
        if type(group) is not tuple or not 2<=len(group)<=graph.size:
            raise ValueError("at least two distinct value buckets required")
        gmask=0
        bucket_masks=[]
        for bucket in group:
            if type(bucket) is not tuple or not 1<=len(bucket)<=graph.size:
                raise ValueError("nonempty bounded tuple required")
            mask=0
            for key in bucket:
                meter.pay(2,4)
                if type(key) is not str or key not in lookup:
                    raise ValueError("unknown group fact")
                bit=1<<lookup[key]
                if (all_used|gmask|mask)&bit:
                    raise ValueError("duplicate or overlapping group membership")
                mask|=bit
            meter.pay(1,1)
            gmask|=mask
            bucket_masks.append(mask)
        for mask in bucket_masks:
            meter.pay(1,1)
            other=gmask^mask
            for v in _vertices(mask):
                meter.pay(1,4)
                if other & ~graph.forbidden[v]:
                    raise ValueError("group cross-value pair not explicitly forbidden")
        meter.pay(1,1)
        all_used|=gmask
        checked.append(tuple(bucket_masks))
    return tuple(checked),all_used


def _group_cap(mask,checked,used,meter=None):
    if meter is not None: meter.pay(1,2)
    cap=(mask & ~used).bit_count()
    for group in checked:
        best=0
        for bucket in group:
            if meter is not None: meter.pay(1,2)
            best=max(best,(mask & bucket).bit_count())
        cap+=best
    return cap


def component_max_clique(graph: CompatibilityGraph,budget: int,*,
                         groups: Groups=()) -> ComponentResult:
    """Same whole work cap includes every preprocessing and search phase."""
    meter=_Work(budget,graph.size)
    rows=graph.rows
    best=1 if graph.size else 0
    bestsize=best.bit_count()
    certificates=[]
    partitioned=False
    accepted=()
    checked=()
    used=0
    preprocessing=0

    def improve(r,s):
        nonlocal best,bestsize
        if s>bestsize: best,bestsize=r,s

    def core(p,k):
        while p:
            meter.pay(1,1)
            if p.bit_count()<k: return 0
            reject=0
            for v in _vertices(p):
                meter.pay(2,4)
                if (rows[v]&p).bit_count()+1<k:
                    meter.pay(0,1)
                    reject|=1<<v
            if not reject: return p
            meter.pay(1,2)
            p&=~reject
        return 0

    def color(p):
        ordered,bounds,classes=[],[],[]
        remaining=p
        c=0
        while remaining:
            meter.pay(1,1)
            c+=1
            available=remaining
            cls=0
            while available:
                meter.pay(2,8)
                bit=available&-available
                v=bit.bit_length()-1
                cls|=bit
                ordered.append(v)
                bounds.append(c)
                remaining^=bit
                available&=~bit & ~rows[v]
            classes.append(cls)
        return ordered,bounds,classes

    def expand(r,s,p,precolored=None):
        meter.pay(1,1)
        if s+p.bit_count()<=bestsize: return
        before=p
        p=core(p,bestsize-s+1)
        if not p: return
        if precolored is not None and before==p:
            ordered,bounds,_=precolored
        else:
            ordered,bounds,_=color(p)
        for v,bound in zip(reversed(ordered),reversed(bounds)):
            meter.pay(1,2)
            if s+bound<=bestsize: return
            bit=1<<v
            if not p&bit: continue
            nr=r|bit
            improve(nr,s+1)
            meter.pay(1,2)
            child=p&rows[v]
            if child:
                expand(nr,s+1,child)
            p^=bit

    status="complete"
    masks=[]
    try:
        # Seed is included in preprocessing/search cap; retains a feasible
        # prefix even if subsequent group verification or partition cuts off.
        p,r,s=graph.all_vertices,0,0
        while p and graph.size>1:
            meter.pay(1,5)
            bit=p&-p;v=bit.bit_length()-1
            r|=bit;p&=rows[v];s+=1;improve(r,s)
        if groups:
            checked,used=_group_masks(graph,groups,meter)
            accepted=groups
        elif type(groups) is not tuple:
            raise ValueError("immutable groups required")
        # Full-graph witness proves optimum without discovery. If no graph
        # decomposition is stored, the independent upper remains n.
        if bestsize==graph.size:
            preprocessing=meter.used
        else:
            masks=_partition(graph,meter)
            certificates=[LocalBound(_ids(graph,mask)) for mask in masks]
            partitioned=True
            preprocessing=meter.used
            for i,mask in enumerate(masks):
                bound=certificates[i]
                if checked:
                    cap=_group_cap(mask,checked,used,meter)
                    bound=replace(bound,group_upper=cap)
                    certificates[i]=bound
                if bound.certificate_upper<=bestsize: continue
                pre=color(mask)
                # Full partition is committed only after complete coloring.
                bound=replace(bound,colors=tuple(_ids(graph,cls) for cls in pre[2]))
                certificates[i]=bound
                if bound.certificate_upper<=bestsize: continue
                expand(0,0,mask,pre)
                # With a global incumbent, traversal establishes that the
                # component cannot improve current best, not its own optimum.
                certificates[i]=replace(bound,searched_upper=bestsize)
    except _Cutoff:
        status="budget_exhausted"
        if not partitioned:
            preprocessing=meter.used
    if partitioned:
        independent=max((b.certificate_upper for b in certificates),default=0)
        algorithm=max((b.algorithm_upper for b in certificates),default=0)
    else:
        independent=algorithm=graph.size
    if algorithm<=bestsize:
        status="complete"
        algorithm=bestsize
    if status=="complete" and algorithm!=bestsize:
        raise AssertionError("inconsistent completed bound")
    result=SearchResult("max_clique_components",_ids(graph,best),status,meter.used,
                        meter.budget,algorithm)
    return ComponentResult(result,tuple(certificates),accepted,partitioned,
                           independent,preprocessing)


def component_maximal_cliques(graph: CompatibilityGraph,budget: int,*,
                              output_limit: int=MAX_OUTPUT) -> ComponentEnumeration:
    if type(output_limit) is not int or not 1<=output_limit<=MAX_OUTPUT:
        raise ValueError("invalid output_limit")
    meter=_Work(budget,graph.size)
    masks=[];components=();partitioned=False;preprocessing=0
    rows=graph.rows

    class OutputCutoff(Exception): pass

    def bk(r,p,x):
        meter.pay(1,1)
        if not p and not x:
            if len(masks)>=output_limit: raise OutputCutoff
            masks.append(r);return
        pivot=-1;score=-1
        for v in _vertices(p|x):
            meter.pay(1,4)
            count=(rows[v]&p).bit_count()
            if count>score: pivot,score=v,count
        meter.pay(1,1)
        candidates=p & ~rows[pivot] if pivot>=0 else p
        for v in _vertices(candidates):
            meter.pay(1,7)
            bit=1<<v
            bk(r|bit,p&rows[v],x&rows[v])
            p^=bit;x|=bit

    status="complete"
    try:
        parts=_partition(graph,meter)
        components=tuple(_ids(graph,p) for p in parts)
        partitioned=True;preprocessing=meter.used
        if not parts: bk(0,0,0)
        for part in parts: bk(0,part,0)
    except _Cutoff:
        status="budget_exhausted"
        if not partitioned:preprocessing=meter.used
    except OutputCutoff:
        status="output_limit"
    result=EnumerationResult("bk_components_pivot",tuple(_ids(graph,m) for m in masks),
                             status,meter.used,meter.budget)
    return ComponentEnumeration(result,components,partitioned,preprocessing)


def _verify_partition(graph,parts):
    """Return bitmasks if complete partition is independently valid."""
    if type(parts) is not tuple or len(parts)>graph.size:
        return None
    lookup={v:i for i,v in enumerate(graph.ids)}
    used=0;masks=[]
    for part in parts:
        if type(part) is not tuple or not 1<=len(part)<=graph.size:
            return None
        mask=0
        for key in part:
            if type(key) is not str or key not in lookup:return None
            bit=1<<lookup[key]
            if (used|mask)&bit:return None
            mask|=bit
        if part!=_ids(graph,mask):return None
        for v in _vertices(mask):
            if graph.rows[v]&~mask:return None
        used|=mask;masks.append(mask)
    return tuple(masks) if used==graph.all_vertices else None


def _verify_groups_independent(graph,groups):
    """Separate straightforward pairwise verifier, no solver mask builder."""
    if type(groups) is not tuple or len(groups)>graph.size:
        return None
    ids_to_index={x:i for i,x in enumerate(graph.ids)}
    assigned=set()
    all_masks=[]
    for group in groups:
        if type(group) is not tuple or not 2<=len(group)<=graph.size:
            return None
        values=[]
        for bucket in group:
            if type(bucket) is not tuple or not 1<=len(bucket)<=graph.size:
                return None
            value=[]
            for key in bucket:
                if type(key) is not str or key not in ids_to_index or key in assigned:
                    return None
                assigned.add(key)
                value.append(ids_to_index[key])
            values.append(value)
        for i,bucket in enumerate(values):
            for other in values[i+1:]:
                for a in bucket:
                    for b in other:
                        if not graph.forbidden[a]//(2**b)%2:
                            return None
        all_masks.append(tuple(sum(2**v for v in bucket) for bucket in values))
    return tuple(all_masks),sum(2**ids_to_index[key] for key in assigned)


def verify_component_result(graph: CompatibilityGraph,result: ComponentResult,*,
                            budget: int,groups: Groups=()) -> bool:
    """Independent structural caps and witness, not exhaustive-search proof.

    If independently_certified is true after this check, the actual witness
    meets the independently validated component/color/functional upper bound.
    Otherwise strong searched_upper is an algorithm claim, not a local proof.
    """
    if (not isinstance(result,ComponentResult) or not isinstance(result.search,SearchResult)
            or result.search.operator!="max_clique_components"
            or type(result.partition_complete) is not bool
            or type(result.preprocessing_work) is not int
            or type(result.search.work) is not int
            or not 0<=result.preprocessing_work<=result.search.work
            or type(result.search.upper_bound) is not int
            or type(result.independent_upper) is not int):
        return False
    if result.verified_groups not in ((),groups):return False
    # Group checks independent of search budget; bounded by graph cap.
    group_receipt=_verify_groups_independent(graph,result.verified_groups)
    if group_receipt is None:return False
    checked,used=group_receipt
    r=result.search
    normalized=replace(r,operator="max_clique_color",
                       upper_bound=(len(r.witness) if r.complete else graph.size))
    if not verify_search_result(graph,normalized,operator="max_clique_color",budget=budget):
        return False
    if not result.partition_complete:
        return (not result.bounds and result.independent_upper==graph.size
                and r.upper_bound==graph.size and (not r.complete or len(r.witness)==graph.size))
    if type(result.bounds) is not tuple or any(not isinstance(b,LocalBound) for b in result.bounds):return False
    masks=_verify_partition(graph,tuple(b.vertices for b in result.bounds))
    if masks is None:return False
    witness_set=set(r.witness)
    for b,mask in zip(result.bounds,masks):
        # Even an algorithm-claimed upper may not contradict a directly
        # observed valid subset of the returned witness in that component.
        local_witness=sum(x in witness_set for x in b.vertices)
        if b.colors:
            if type(b.colors) is not tuple:return False
            assigned=0
            for cls in b.colors:
                if type(cls) is not tuple or not cls:return False
                cm=0
                for key in cls:
                    if type(key) is not str or key not in graph.ids:return False
                    bit=1<<graph.ids.index(key)
                    if (assigned|cm)&bit or not mask&bit:return False
                    cm|=bit
                for v in _vertices(cm):
                    if graph.rows[v]&cm:return False
                assigned|=cm
            if assigned!=mask:return False
        elif type(b.colors) is not tuple:return False
        if b.group_upper is not None:
            if not checked or type(b.group_upper) is not int or b.group_upper!=_group_cap(mask,checked,used):
                return False
        if b.searched_upper is not None:
            if (type(b.searched_upper) is not int or
                    not local_witness<=b.searched_upper<=len(r.witness)):
                return False
        if b.algorithm_upper<local_witness:return False
    independent=max((b.certificate_upper for b in result.bounds),default=0)
    algorithm=max((b.algorithm_upper for b in result.bounds),default=0)
    if independent!=result.independent_upper or not len(r.witness)<=algorithm<=independent<=graph.size:
        return False
    if r.upper_bound!=algorithm:return False
    if r.complete!=(algorithm==len(r.witness)):return False
    return True


def verify_component_enumeration(graph: CompatibilityGraph,result: ComponentEnumeration,*,
                                 budget: int,output_limit: int=MAX_OUTPUT) -> bool:
    if (not isinstance(result,ComponentEnumeration)
            or not isinstance(result.result,EnumerationResult)
            or result.result.operator!="bk_components_pivot"
            or type(result.partition_complete) is not bool
            or type(result.preprocessing_work) is not int
            or type(result.result.work) is not int
            or not 0<=result.preprocessing_work<=result.result.work):
        return False
    if result.partition_complete:
        if _verify_partition(graph,result.components) is None:return False
    elif result.components or result.result.witnesses or result.result.complete:return False
    normalized=replace(result.result,operator="bk_pivot")
    return verify_enumeration_result(graph,normalized,budget=budget,output_limit=output_limit,
                                     degeneracy=False,pivoting=True)
