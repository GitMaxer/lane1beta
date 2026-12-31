"""Cost-qualified selection of exact full vs learned manifold M encodings.

A chart can be scientifically qualified yet uneconomical for a live owner.
Select only from fixed current witnessed charts. Calculate actual serialized
page+directory+active-chart bytes from live evidence and deterministic packing;
do not evaluate a held inference or choose by output tokens. Inactive chart
registry bytes are disclosed separately, not silently counted as zero.
"""
from dataclasses import dataclass
from itertools import combinations
from ..hkb.contract import require
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from .manifold import Chart,ManifoldMemory,ManifoldSlot,Page,_directory as mdir,_route
from .orthogonal import OrthoMemory,OrthoPage,_directory as odir

def _live(body,predicates):
    items=[]
    for prefix in sorted(body._postings):
        pred,role=prefix[3:5]
        if pred not in predicates:continue
        left,right=body.roles[pred]
        key=prefix+(right if role==left else left,)
        f=factual(body,_probe(key))
        if f.paired.rows:items.append((Slot.from_facts(key,f),f.paired,f.evidence.groups))
    return items

def _chunks(slots,width,count,cap=None):
    out=[];chunk=[];size=0
    for s in slots:
        n=count(s)
        if chunk and (size+n>width*3//4 or cap is not None and len(chunk)>=cap):
            out.append(tuple(chunk));chunk=[];size=0
        chunk.append(s);size+=n
    if chunk:out.append(tuple(chunk))
    return out

def _full_cost(body,predicates,width,seed,items):
    pages=tuple(OrthoPage(x,b"") for x in _chunks([s for s,_,_ in items],width,lambda s:3*s.mask.bit_count()))
    return len(pages)*width*8+len(odir(body,predicates,width,seed,pages))+72

def _chart_cost(body,predicates,width,seed,items,selected,matches,residual_limit=0):
    order=sorted(selected,key=lambda c:(c.rank,c.digest));slots=[]
    for s,_,_ in items:
        eligible=matches[s.key]
        choices=[(eligible[c.digest][0],c.rank,c.digest,eligible[c.digest][1]) for c in order if c.digest in eligible]
        if choices:
            count,_,pin,residual=min(choices)
            slots.append(ManifoldSlot(s,count,pin,residual))
        else:slots.append(ManifoldSlot(s,3*s.mask.bit_count(),None))
    pages=tuple(Page(x,b"") for x in _chunks(slots,width,lambda s:s.count,64))
    return len(pages)*width*8+len(mdir(body,predicates,width,seed,selected,pages,residual_limit))+72+sum(c.nbytes() for c in selected)

@dataclass(frozen=True)
class Decision:
    selected:tuple
    full_bytes:int
    selected_bytes:int
    inactive_catalog_bytes:int
    candidate_count:int
    evaluated_subsets:int
    minimum_saving:float
    reason:str
    residual_limit:int=0

def choose(body,predicates,charts,*,width=256,seed=9413,minimum_saving=.03,residual_limit=0):
    require(type(charts)is tuple and len(charts)<=64 and all(type(c)is Chart for c in charts) and len({c.digest for c in charts})==len(charts),"bounded chart registry")
    require(type(minimum_saving) is float and 0<=minimum_saving<1,"byte threshold")
    require(type(residual_limit)is int and 0<=residual_limit<=2,"bounded residual limit")
    epoch=body._atlas.epoch;items=_live(body,predicates)
    valid=tuple(c for c in charts if c.current() and c.accepted)
    full=_full_cost(body,predicates,width,seed,items);beste=full;best=();evaluated=0;bestmode=0
    for mode in ((0,residual_limit) if residual_limit else (0,)):
        matches={}
        for s,f,groups in items:
            eligible={}
            for c in valid:
                if c.route!=_route(s.key) or c.mask!=s.mask or set(c.groups).intersection(groups):continue
                if mode:
                    got=c.project_sparse(f,mode)
                    if got is not None:eligible[c.digest]=(len(got[0]),got[1])
                else:
                    coeff=c.project(f)
                    if coeff is not None:eligible[c.digest]=(len(coeff),0)
            matches[s.key]=eligible
        local_cost=full;local=()
        # Exact subset search for small local atlases. Larger catalogs use a
        # bounded greedy admission (not an optimality claim).
        if len(valid)<=8:
            candidates=(x for n in range(1,len(valid)+1) for x in combinations(valid,n))
            for sub in candidates:
                cost=_chart_cost(body,predicates,width,seed,items,sub,matches,mode);evaluated+=1
                if cost<local_cost:local_cost=cost;local=sub
        else:
            remaining=list(valid)
            for _ in range(min(8,len(valid))):
                options=[]
                for c in remaining:
                    sel=local+(c,);cost=_chart_cost(body,predicates,width,seed,items,sel,matches,mode);evaluated+=1
                    options.append((cost,c.digest,c))
                cost,_,chosen=min(options,key=lambda x:(x[0],x[1]))
                if cost>=local_cost:break
                local+=(chosen,);local_cost=cost;remaining.remove(chosen)
        if local_cost<beste:beste=local_cost;best=local;bestmode=mode
    if full-beste<minimum_saving*full or not best:
        best=();beste=full;bestmode=0;reason="full_cost_preferred"
    else:reason="qualified_saving"
    require(body._atlas.epoch==epoch and all(c.current() for c in best),"concurrent evidence")
    inactive=sum(c.nbytes() for c in charts if c not in best)
    return Decision(tuple(c.digest for c in best),full,beste,inactive,len(valid),evaluated,minimum_saving,reason,bestmode)

@dataclass(frozen=True)
class AdaptiveMemory:
    backend:object
    charts:tuple
    decision:Decision
    minimum_saving:float
    residual_limit:int=0
    @classmethod
    def acquire(cls,body,predicates,charts,*,width=256,seed=9413,minimum_saving=.03,residual_limit=0):
        predicates=tuple(sorted(predicates))
        d=choose(body,predicates,charts,width=width,seed=seed,minimum_saving=minimum_saving,residual_limit=residual_limit)
        chosen=tuple(c for pin in d.selected for c in charts if c.digest==pin)
        b=(ManifoldMemory.acquire(body,predicates,chosen,width=width,seed=seed,residual_limit=d.residual_limit) if chosen
           else OrthoMemory.acquire(body,predicates,width=width,seed=seed))
        a=b.allocation();cost=a["payload"]+a["directory"]+a["generation_and_epoch"]+a.get("chart_bytes",0)
        require(cost==d.selected_bytes,"estimated/actual storage divergence")
        return cls(b,charts,d,minimum_saving,residual_limit)
    def refresh(self):
        b=self.backend
        require(b._same_owner(),"owner replaced")
        d=choose(b.owner,b.predicates,self.charts,width=b.width,seed=b.seed,minimum_saving=self.minimum_saving,residual_limit=self.residual_limit)
        if (d.selected,d.residual_limit)==(self.decision.selected,self.decision.residual_limit):
            new=b.refresh()
            a=new.allocation()
            require(a["payload"]+a["directory"]+a["generation_and_epoch"]+a.get("chart_bytes",0)==d.selected_bytes,
                    "estimated/actual storage divergence")
            return AdaptiveMemory(new,self.charts,d,self.minimum_saving,self.residual_limit)
        return AdaptiveMemory.acquire(b.owner,b.predicates,self.charts,width=b.width,seed=b.seed,minimum_saving=self.minimum_saving,residual_limit=self.residual_limit)
    def allocation(self):
        return dict(self.backend.allocation(),selected_bytes=self.decision.selected_bytes,
                    inactive_catalog_bytes=self.decision.inactive_catalog_bytes,
                    with_catalog_bytes=self.decision.selected_bytes+self.decision.inactive_catalog_bytes,
                    reason=self.decision.reason)
