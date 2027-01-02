"""Source-only, group-balanced target-anchor acquisition (no identity search).

The caller supplies a finite exact common-entity inventory. Source coordinates
are measured first; target coordinates never participate in priority. HKB
adapter verifies selected target associations *after* reads and refuses wrong
or incomplete associations without retry. Plans and maps are candidate only.
"""
from __future__ import annotations
from dataclasses import dataclass,field,replace
from time import perf_counter
import numpy as np
from .benchmark_wisdm_interspace import weights,moments
from .cross_space import RegionSpec,Atlas,extract
from .cross_space_ranked import align_ranked
from ..hkb.contract import Query

METHODS=("d_opt","farthest","random","prefix")

@dataclass(frozen=True)
class AcquisitionPlan:
    selected:tuple[int,...]
    group_counts:tuple[tuple[int,int],...]
    condition:float
    logdet:float
    rank:int
    source_rows:int
    source_bytes:int
    planner_ms:float
    examined_candidates:int
    execution_permitted:bool=field(default=False,init=False)


def acquire_indices(X,groups,budget,*,method="d_opt",seed=0,ridge=.1):
    start=perf_counter();X=np.asarray(X,float);g=np.asarray(groups)
    if (X.ndim!=2 or not 1<=X.shape[1]<=128 or not 1<=len(X)<=4096 or g.shape!=(len(X),)
        or g.dtype.kind not in "iu" or not np.isfinite(X).all() or type(budget)is not int
        or not 1<=budget<=len(X)or method not in METHODS or not np.isfinite(ridge)or ridge<=0):
        raise ValueError("bounded source-only anchor inventory")
    w=weights(g);mu,scale=moments(X,w);z=(X-mu)/scale
    Z=np.column_stack((np.ones(len(z)),z));d=Z.shape[1]
    _,gi=np.unique(g,return_inverse=True);counts=np.zeros(max(gi)+1,dtype=int)
    available=np.ones(len(X),bool);selected=[];examined=0
    G=ridge*np.eye(d);inv=np.eye(d)/ridge
    # Farthest-first traversal begins at the farthest standardized point
    # from the source centroid; random uses a single reproducible ordering.
    dist=np.einsum('ij,ij->i',z,z);priority=np.empty(len(X),int)
    priority[np.random.default_rng(seed).permutation(len(X))]=np.arange(len(X))
    for _ in range(budget):
        minimum=min(counts[gi[available]])
        candidates=np.flatnonzero(available & (counts[gi]==minimum));examined+=len(candidates)
        if method=="d_opt":
            v=Z[candidates];scores=np.einsum('ij,jk,ik->i',v,inv,v,optimize=True);i=int(candidates[np.argmax(scores)])
        elif method=="farthest":i=int(candidates[np.argmax(dist[candidates])])
        elif method=="random":i=int(candidates[np.argmin(priority[candidates])])
        else:i=int(candidates[0])
        selected.append(i);available[i]=False;counts[gi[i]]+=1
        v=Z[i];G+=np.outer(v,v)
        if method=="d_opt":
            u=inv@v;inv-=np.outer(u,u)/(1.+v@u);inv=(inv+inv.T)*.5
        if method=="farthest":
            new=np.sum((z-z[i])**2,axis=1);dist=new if len(selected)==1 else np.minimum(dist,new)
    rank=int(np.linalg.matrix_rank(Z[selected]));cond=float(np.linalg.cond(G));sign,ld=np.linalg.slogdet(G)
    if sign!=1:raise ArithmeticError("non-positive information geometry")
    return AcquisitionPlan(tuple(selected),tuple((int(k),int(c))for k,c in zip(np.unique(g),counts)),cond,float(ld),rank,len(X),X.nbytes,
                           1000*(perf_counter()-start),examined)

@dataclass(frozen=True)
class AnchorInventory:
    anchor:str
    source_packet:bytes
    target_packet:bytes
    caller_group:int

@dataclass(frozen=True)
class ObservedSourceQuery:
    anchor:str
    source_packet:bytes

@dataclass(frozen=True)
class HKBAnchorAcquisition:
    status:str
    plan:AcquisitionPlan|None
    atlas:Atlas|None
    alignment:object|None
    source_reads:int
    target_reads:int
    source_bytes:int
    target_bytes:int
    source_inspected:int
    target_inspected:int
    execution_permitted:bool=field(default=False,init=False)


def _rows(region,inventory,side):
    """Require exact packet/anchor associations, never a nearest match."""
    points={p.anchor:p for p in region.points}
    out=[]
    for v in inventory:
        p=points.get(v.anchor);packet=Query.parse(getattr(v,side+'_packet')).wire()
        if p is None or packet not in {r.packet for r in p.evidence}:return None
        out.append(p)
    return out


def _source_components(points,inventory):
    # Declared group may conservatively join observed groups but never split
    # a shared actual source witness into independent acquisition quotas.
    parent=list(range(len(points)))
    def root(i):
        while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={}
    for i,(p,v)in enumerate(zip(points,inventory,strict=True)):
        for k in {('caller',v.caller_group)}|{('source',pin[2])for pin in p.pins}:
            if k in seen:
                a,b=root(i),root(seen[k]);parent[max(a,b)]=min(a,b)
            else:seen[k]=i
    return tuple(root(i)for i in range(len(points)))


def acquire_hkb(body,source:RegionSpec,target:RegionSpec,fit_inventory:tuple[AnchorInventory,...],cal_inventory:tuple[AnchorInventory,...],
                budget,*,method="d_opt",seed=0,ranks=(1,2),tolerance=.045,min_cal_coverage=.3,predictive_queries=()):
    inv=(*fit_inventory,*cal_inventory)
    if (not fit_inventory or not cal_inventory or len(inv)>128 or any(type(v)is not AnchorInventory or type(v.caller_group)is not int for v in inv)
        or len(set(v.anchor for v in inv))!=len(inv)or source.key==target.key or source.scope!=target.scope
        or len({v.source_packet for v in inv})!=len(inv)or len({v.target_packet for v in inv})!=len(inv)
        or not set(v.source_packet for v in inv)<=set(source.packets)or not set(v.target_packet for v in inv)<=set(target.packets)):
        raise ValueError("explicit disjoint common-entity inventory")
    if (type(predictive_queries)is not tuple or any(type(v)is not ObservedSourceQuery for v in predictive_queries)
        or len(predictive_queries)>4096 or len({v.anchor for v in predictive_queries})!=len(predictive_queries)
        or set(v.anchor for v in predictive_queries)&set(v.anchor for v in inv)
        or any(v.source_packet not in source.packets for v in predictive_queries)
        or (method=="a_opt" and not predictive_queries)):
        raise ValueError("explicit held source query geometry, disjoint from FIT/CAL")
    # Validate canonical target query context without reading target content.
    for spec,side in ((source,"source"),(target,"target")):
        canonical=[]
        for v in inv:
            q=Query.parse(getattr(v,side+"_packet"))
            if (q.scope,q.context,q.time)!=(spec.scope,spec.context,spec.time)or len(q.orientations)!=1:
                raise ValueError("inventory query context")
            canonical.append(q.wire())
        if len(set(canonical))!=len(inv):raise ValueError("canonical duplicate inventory query")
    # Query source packets are read together with actual source region;
    # no query target packet is accepted by this interface.
    src=extract(body,(source,));a=src.region(source.key);points=_rows(a,inv,'source')
    def rejected(status,plan=None,tgt=None):
        return HKBAnchorAcquisition(status,plan,None,None,src.hkb_calls,0 if tgt is None else tgt.hkb_calls,
            src.receipt_bytes,0 if tgt is None else tgt.receipt_bytes,src.hkb_inspected,0 if tgt is None else tgt.hkb_inspected)
    if points is None:return rejected('source_inventory_not_observed')
    groups=_source_components(points,inv);n=len(fit_inventory)
    if set(groups[:n])&set(groups[n:]):return rejected('source_fit_cal_dependency')
    if predictive_queries:
        qp=_rows(a,predictive_queries,'source')
        if qp is None:return rejected('query_source_not_observed')
        from .predictive_anchor_acquisition import acquire_predictive_indices
        plan=acquire_predictive_indices([p.coordinate for p in points[:n]],groups[:n],
            [p.coordinate for p in qp],budget,method=method,seed=seed)
    else:plan=acquire_indices([p.coordinate for p in points[:n]],groups[:n],budget,method=method,seed=seed)
    choice=tuple(fit_inventory[i]for i in plan.selected)
    reads=(*choice,*cal_inventory);tgt=extract(body,(replace(target,packets=tuple(v.target_packet for v in reads)),))
    b=tgt.region(target.key)
    observed=_rows(b,reads,'target');by_anchor={v.anchor:v.identity for v in points}
    if observed is None or any(by_anchor[p.anchor]!=p.identity for p in observed):
        return rejected('target_inventory_not_observed',plan,tgt)
    a2=Atlas(src.namespace,tuple(sorted((a,b),key=lambda r:r.spec.key)),src.hkb_calls+tgt.hkb_calls,src.hkb_inspected+tgt.hkb_inspected)
    m=align_ranked(a2,source.key,target.key,fit_anchors=tuple(v.anchor for v in choice),validation_anchors=tuple(v.anchor for v in cal_inventory),
                   ranks=ranks,tolerance=tolerance,min_cal_coverage=min_cal_coverage)
    return HKBAnchorAcquisition(m.status,plan,a2,m,src.hkb_calls,tgt.hkb_calls,src.receipt_bytes,tgt.receipt_bytes,src.hkb_inspected,tgt.hkb_inspected)
