"""Experimental opportunistic independent root bounds for static core+color.

Retains completed root elimination rounds and an already computed root color
partition. Optional lazy functional proof uses only explicit hard-forbidden
cross-value pairs on the surviving root set. No extra memory authority or
semantic claim. All capture/inspection/validation work charged within solver.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

try:
    from .operators import CompatibilityGraph, SearchResult, verify_search_result
    from .hybrid_clique import _Work, _Cutoff, _vertices
except ImportError:
    from operators import CompatibilityGraph, SearchResult, verify_search_result
    from hybrid_clique import _Work, _Cutoff, _vertices


@dataclass(frozen=True)
class RootProof:
    floor: int
    elimination_rounds: tuple[int,...]
    color_order: tuple[int,...]
    color_bounds: tuple[int,...]
    active_groups: tuple[tuple[int,...],...]


@dataclass(frozen=True)
class RootCertificateResult:
    search: SearchResult
    proof: RootProof
    independent_upper: int
    capture_work: int
    group_inspection_work: int
    group_validation_work: int
    group_attempted: bool
    group_used: bool

    @property
    def independently_certified(self):
        return len(self.search.witness)==self.independent_upper


def root_certificate_max_clique(graph: CompatibilityGraph,budget: int,*,
                                groups: tuple=(),lazy_groups: bool=False) -> RootCertificateResult:
    """Static core+color with opportunity-limited capture and optional groups."""
    if type(lazy_groups) is not bool:
        raise ValueError("lazy_groups must be bool")
    meter=_Work(budget,graph.size)
    rows=graph.rows
    best=1 if graph.size else 0
    bestsize=best.bit_count()
    floor=bestsize
    rounds=[]
    proof_remaining=graph.all_vertices
    captured_order=()
    captured_bounds=()
    captured_groups=()
    independent_upper=graph.size
    capture_work=inspection_work=validation_work=0
    group_attempted=False
    group_used=False

    class ProofReached(Exception):
        pass

    def capture(scalar,bitops=0):
        nonlocal capture_work
        cost=scalar+meter.words*bitops
        # If copying would exceed the available budget, skip this additional
        # proof (not a search branch); do not spend nonexistent work.
        if meter.used+cost>meter.budget:
            return False
        meter.pay(scalar,bitops)
        capture_work+=cost
        return True

    def refresh():
        nonlocal independent_upper
        cap=proof_remaining.bit_count()
        if captured_order:
            cap=min(cap,captured_bounds[-1])
        independent_upper=max(floor,cap)

    def improve(r,s):
        nonlocal best,bestsize
        if s>bestsize:
            best,bestsize=r,s
        if bestsize>=independent_upper:
            raise ProofReached

    def core(p,k,root):
        nonlocal proof_remaining
        while p:
            meter.pay(1,1)
            if p.bit_count()<k:return 0
            reject=0
            for v in _vertices(p):
                meter.pay(2,4)
                d=(rows[v]&p).bit_count()
                if d+1<k:
                    meter.pay(0,1)
                    reject|=1<<v
            if not reject:return p
            meter.pay(1,2)
            # Retain exactly a contiguous sequence of already completed
            # root-core rounds. A missed round forbids capturing later ones.
            if root and p==proof_remaining and capture(2,3):
                rounds.append(reject)
                proof_remaining&=~reject
                refresh()
                if bestsize>=independent_upper:
                    raise ProofReached
            p&=~reject
        return 0

    def color(p):
        ordered,bounds=[],[]
        remaining=p;c=0
        while remaining:
            meter.pay(1,1)
            c+=1;available=remaining
            while available:
                meter.pay(2,7)
                bit=available&-available;v=bit.bit_length()-1
                ordered.append(v);bounds.append(c)
                remaining^=bit;available&=~bit & ~rows[v]
        return ordered,bounds

    def prospective_groups(p):
        nonlocal inspection_work,validation_work,group_attempted,group_used,captured_groups,independent_upper
        if not lazy_groups or not groups or bestsize>=independent_upper:
            return
        group_attempted=True
        start=meter.used
        proposals=[]
        used=0
        seen=0
        reduction=0
        try:
            if type(groups) is not tuple or len(groups)>graph.size:
                raise ValueError("bounded group tuple required")
            meter.pay(graph.size)
            lookup={key:i for i,key in enumerate(graph.ids)}
            for group in groups:
                if type(group) is not tuple or not 2<=len(group)<=graph.size:
                    raise ValueError("need distinct value buckets")
                active=[]
                group_mask=0
                for bucket in group:
                    if type(bucket) is not tuple or not 1<=len(bucket)<=graph.size:
                        raise ValueError("empty or malformed bucket")
                    mask=0
                    for key in bucket:
                        meter.pay(2,4)
                        if type(key) is not str or key not in lookup:
                            raise ValueError("unknown group id")
                        bit=1<<lookup[key]
                        if seen&bit:raise ValueError("overlapping proposed groups")
                        seen|=bit
                        if p&bit:mask|=bit
                    if mask:
                        meter.pay(1,1)
                        active.append(mask)
                        group_mask|=mask
                if len(active)>1:
                    meter.pay(1+len(active),len(active)+1)
                    reduction+=group_mask.bit_count()-max(x.bit_count() for x in active)
                    used|=group_mask
                    proposals.append(tuple(active))
            meter.pay(1,1)
            hypothetical=max(floor,p.bit_count()-reduction)
        except _Cutoff:
            return
        finally:
            inspection_work+=meter.used-start
        if hypothetical>=independent_upper:
            return # No forbidden-pair validation if cap cannot improve proof.
        start=meter.used
        try:
            for group in proposals:
                meter.pay(1,len(group))
                gmask=0
                for bucket in group:gmask|=bucket
                for bucket in group:
                    meter.pay(1,1)
                    other=gmask^bucket
                    for v in _vertices(bucket):
                        meter.pay(1,4)
                        if other & ~graph.forbidden[v]:
                            raise ValueError("group cross-value pair not explicitly forbidden")
            # Commit only after every relevant pair has been verified.
            meter.pay(1+sum(len(g) for g in proposals))
            captured_groups=tuple(proposals)
            group_used=True
            independent_upper=hypothetical
        except _Cutoff:
            return
        finally:
            validation_work+=meter.used-start
        if bestsize>=independent_upper:
            raise ProofReached

    def expand(r,s,p,root=False):
        nonlocal captured_order,captured_bounds
        meter.pay(1,1)
        if p.bit_count()<bestsize-s+1:return
        p=core(p,bestsize-s+1,root)
        if not p:return
        meter.pay(1) # static bound choice, same convention as hybrid
        ordered,bounds=color(p)
        if root and p==proof_remaining and capture(2+2*len(ordered),1):
            captured_order=tuple(ordered)
            captured_bounds=tuple(bounds)
            refresh()
            if bestsize>=independent_upper:
                raise ProofReached
            prospective_groups(p)
        for v,bound in zip(reversed(ordered),reversed(bounds)):
            meter.pay(1,2)
            if s+bound<=bestsize:return
            bit=1<<v
            if not p&bit:continue
            nr=r|bit
            improve(nr,s+1)
            meter.pay(1,2)
            child=p&rows[v]
            if child:expand(nr,s+1,child)
            p^=bit

    status="complete"
    if graph.size>1:
        try:
            p,r,s=graph.all_vertices,0,0
            while p:
                meter.pay(1,5)
                bit=p&-p;v=bit.bit_length()-1
                r|=bit;p&=rows[v];s+=1;improve(r,s)
            floor=bestsize
            expand(0,0,graph.all_vertices,True)
        except ProofReached:
            # No more search required under the verified independent root cap.
            pass
        except _Cutoff:
            status="budget_exhausted"
    # If greedy itself reached n or cut off before root, its floor can safely
    # remain the initial singleton; size-n bound already sufficient.
    if bestsize==independent_upper:
        status="complete"
    search=SearchResult("max_clique_root_certificate",
                        tuple(graph.ids[v] for v in _vertices(best)),status,
                        meter.used,meter.budget,
                        bestsize if status=="complete" else independent_upper)
    return RootCertificateResult(search,RootProof(floor,tuple(rounds),captured_order,
                       captured_bounds,captured_groups),independent_upper,capture_work,
                       inspection_work,validation_work,group_attempted,group_used)


def verify_root_certificate(graph: CompatibilityGraph,result: RootCertificateResult,*,
                            budget: int,groups: tuple=(),lazy_groups: bool=False)->bool:
    """Independent root proof check, plus local witness receipt validation.

    It does not independently replay completed branch traversal; only an
    independently verified upper bound reached by the witness proves
    optimum without replay.
    """
    if (not isinstance(result,RootCertificateResult) or not isinstance(result.search,SearchResult)
            or not isinstance(result.proof,RootProof)
            or result.search.operator!="max_clique_root_certificate"):
        return False
    r=result.search;p=result.proof
    normalized=replace(r,operator="max_clique_color",
                   upper_bound=len(r.witness) if r.complete else graph.size)
    if not verify_search_result(graph,normalized,operator="max_clique_color",budget=budget):
        return False
    count=len(r.witness)
    numbers=(p.floor,result.independent_upper,result.capture_work,
             result.group_inspection_work,result.group_validation_work,r.upper_bound)
    if any(type(x) is not int or x<0 for x in numbers):return False
    if not p.floor<=count<=r.upper_bound<=result.independent_upper<=graph.size:return False
    if result.capture_work+result.group_inspection_work+result.group_validation_work>r.work:return False
    if type(result.group_attempted) is not bool or type(result.group_used) is not bool:return False
    if (result.group_used!=bool(p.active_groups) or
            (result.group_used and not result.group_attempted) or
            (result.group_attempted and not lazy_groups)):return False
    if type(p.elimination_rounds) is not tuple or len(p.elimination_rounds)>graph.size:return False
    remaining=set(range(graph.size))
    for mask in p.elimination_rounds:
        if type(mask) is not int or mask<=0 or mask>graph.all_vertices:return False
        eliminated={i for i in range(graph.size) if mask//(2**i)%2}
        if not eliminated<=remaining:return False
        for v in eliminated:
            d=sum(graph.rows[v]//(2**u)%2 for u in remaining)
            if d>=p.floor:return False
        remaining-=eliminated
    cap=len(remaining)
    if type(p.color_order) is not tuple or type(p.color_bounds) is not tuple:return False
    if len(p.color_order)!=len(p.color_bounds):return False
    if p.color_order:
        if (len(p.color_order)!=len(remaining) or any(type(v) is not int for v in p.color_order)
                or set(p.color_order)!=remaining or len(set(p.color_order))!=len(p.color_order)):
            return False
        classes={}
        previous=0
        for v,c in zip(p.color_order,p.color_bounds):
            if type(c) is not int or c<1 or c<previous or c>previous+1:return False
            classes.setdefault(c,[]).append(v)
            previous=c
        for values in classes.values():
            for i,a in enumerate(values):
                for b in values[i+1:]:
                    if graph.rows[a]//(2**b)%2:return False
        cap=min(cap,len(classes))
    if type(p.active_groups) is not tuple or len(p.active_groups)>graph.size:return False
    if p.active_groups:
        # Independently derive active proposals via sets, not solver masks.
        if type(groups) is not tuple or len(groups)>graph.size:return False
        lookup={key:i for i,key in enumerate(graph.ids)}
        seen=set();expected=[]
        for group in groups:
            if type(group) is not tuple or not 2<=len(group)<=graph.size:return False
            buckets=[]
            for bucket in group:
                if type(bucket) is not tuple or not 1<=len(bucket)<=graph.size:return False
                active=set()
                for key in bucket:
                    if type(key) is not str or key in seen or key not in lookup:return False
                    seen.add(key)
                    if lookup[key] in remaining:active.add(lookup[key])
                if active:buckets.append(frozenset(active))
            if len(buckets)>1:expected.append(tuple(buckets))
        actual=[];used=set();group_cap=0
        for group in p.active_groups:
            if type(group) is not tuple or not 2<=len(group)<=graph.size:return False
            buckets=[]
            for mask in group:
                if type(mask) is not int or mask<=0 or mask>graph.all_vertices:return False
                b=frozenset(v for v in range(graph.size) if mask//(2**v)%2)
                if not b<=remaining or b&used:return False
                used.update(b);buckets.append(b)
            for i,bucket in enumerate(buckets):
                for other in buckets[i+1:]:
                    for a in bucket:
                        for b in other:
                            if not graph.forbidden[a]//(2**b)%2:return False
            actual.append(tuple(buckets));group_cap+=max(map(len,buckets))
        if actual!=expected:return False
        new_cap=group_cap+len(remaining-used)
        # Used proposals must materially tighten the already proved upper.
        if max(p.floor,new_cap)>=max(p.floor,cap):return False
        cap=min(cap,new_cap)
    independent=max(p.floor,cap)
    if independent!=result.independent_upper:return False
    if r.complete:
        if r.upper_bound!=count:return False
    else:
        if r.upper_bound!=independent or count>=independent:return False
    return True
