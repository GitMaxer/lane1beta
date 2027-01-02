"""Read-only two-source HKB overlap acquisition; exact typed current proof.

One caller-provided identity inventory, source A/B observed separately,
shared actor/witness groups coalesced, target queried only for chosen FIT
anchors and independent CAL. No inferred identity, graph or target fill.
"""
from __future__ import annotations
from dataclasses import dataclass,field,replace
import numpy as np
from .cross_space import RegionSpec,Region,extract
from .cross_space_ranked import _support_region
from .exact_scope import exact_region_equal
from .predictive_anchor_acquisition import acquire_predictive_indices
from .multichart_acquisition import fit_multichart,MultiChartMap
from .benchmark_wisdm_interspace import weights
from ..hkb.contract import Query
from ..hkb.body import KnowledgeBody

@dataclass(frozen=True)
class MultiAnchor:
    anchor:str
    source_a:bytes
    source_b:bytes
    target:bytes
    caller_group:int

@dataclass(frozen=True)
class MultiQuery:
    anchor:str
    source_a:bytes
    source_b:bytes

@dataclass(frozen=True)
class MultiMapProof:
    namespace:str
    source_support:tuple
    target_support:object
    model:MultiChartMap
    fit_anchors:tuple[str,...]
    cal_anchors:tuple[str,...]
    caller_groups:tuple[int,...]
    fit_components:tuple[int,...]
    cal_components:tuple[int,...]
    model_name:str
    rank:int
    tolerance:float
    min_coverage:float
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class MultiModelOutcome:
    name:str
    status:str
    proof:MultiMapProof|None
    cal_error:float
    cal_coverage:float
    cal_gain:float
    map_bytes:int
    fit_loss:float
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class MultiAcquisition:
    status:str
    plan:object|None
    models:tuple[MultiModelOutcome,...]
    source_reads:int
    target_reads:int
    source_bytes:int
    target_bytes:int
    source_inspected:int
    target_inspected:int
    fit_ms:float
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class MultiProjection:
    status:str
    overlap:tuple[float,...]=()
    target_basis:tuple=()
    target_mean:tuple=()
    target_scale:tuple=()
    unknown_target_rank:int=0
    pins:tuple=()
    roles:tuple=()
    hkb_calls:int=0
    hkb_inspected:int=0
    refit_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)


def _matched(region,items,field):
    p={v.anchor:v for v in region.points};out=[]
    for item in items:
        v=p.get(item.anchor);packet=Query.parse(getattr(item,field)).wire()
        if v is None or packet not in {r.packet for r in v.evidence}:return None
        out.append(v)
    return out


def _groups(points,items):
    sets=[{('caller',v.caller_group)}|{('witness',pin[2])for p in row for pin in p.pins}for row,v in zip(points,items,strict=True)]
    parent=list(range(len(items)));seen={}
    def root(i):
        while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,ss in enumerate(sets):
        for k in ss:
            if k in seen:
                a,b=root(i),root(seen[k]);parent[max(a,b)]=min(a,b)
            else:seen[k]=i
    return tuple(root(i)for i in range(len(items)))


def acquire_multichart_hkb(body,sources,target,fit,cal,queries,budget,*,method='a_opt',seed=0,rank=2,tolerance=.35,min_coverage=.30):
    inv=(*fit,*cal)
    if not np.isfinite(tolerance)or tolerance<=0 or not np.isfinite(min_coverage)or not 0<min_coverage<=1:raise ValueError("explicit numerical CAL policy")
    if (type(sources)is not tuple or len(sources)!=2 or any(type(v)is not RegionSpec for v in (*sources,target))
        or len({v.key for v in (*sources,target)})!=3 or len({v.scope for v in (*sources,target)})!=1
        or not fit or len(cal)<2 or any(type(v)is not MultiAnchor or type(v.caller_group)is not int for v in inv)
        or not queries or any(type(v)is not MultiQuery for v in queries)or len({v.anchor for v in (*inv,*queries)})!=len(inv)+len(queries)):
        raise ValueError('explicit paired typed source/target inventory')
    for spec,items,field in ((sources[0],(*inv,*queries),'source_a'),(sources[1],(*inv,*queries),'source_b'),(target,inv,'target')):
        pp=[]
        for v in items:
            raw=getattr(v,field);q=Query.parse(raw)
            if raw not in spec.packets or (q.scope,q.context,q.time)!=(spec.scope,spec.context,spec.time)or len(q.orientations)!=1:raise ValueError('inventory packet context')
            pp.append(q.wire())
        if len(set(pp))!=len(pp):raise ValueError('duplicate inventory packet')
    src=extract(body,sources);a,b=(src.region(v.key)for v in sources);pa=_matched(a,inv,'source_a');pb=_matched(b,inv,'source_b');qa=_matched(a,queries,'source_a');qb=_matched(b,queries,'source_b')
    def result(status,plan=None,tgt=None,models=(),ms=0.):
        return MultiAcquisition(status,plan,models,src.hkb_calls,0 if tgt is None else tgt.hkb_calls,src.receipt_bytes,0 if tgt is None else tgt.receipt_bytes,src.hkb_inspected,0 if tgt is None else tgt.hkb_inspected,ms)
    if any(v is None for v in (pa,pb,qa,qb))or any(x.identity!=y.identity for x,y in (*zip(pa or (),pb or ()),*zip(qa or (),qb or ()))):return result('source_identity_or_query_not_observed')
    n=len(fit);g=_groups(tuple(zip(pa,pb,strict=True)),inv)
    if set(g[:n])&set(g[n:]):return result('source_fit_cal_dependency')
    X=np.column_stack(([v.coordinate for v in pa[:n]],[v.coordinate for v in pb[:n]]));Q=np.column_stack(([v.coordinate for v in qa],[v.coordinate for v in qb]))
    plan=acquire_predictive_indices(X,g[:n],Q,budget,method=method,seed=seed);chosen=tuple(fit[i]for i in plan.selected);selected=(*chosen,*cal)
    tgt=extract(body,(replace(target,packets=tuple(v.target for v in selected)),));t=tgt.region(target.key);pt=_matched(t,selected,'target')
    amap={v.anchor:v for v in pa};bmap={v.anchor:v for v in pb}
    if pt is None or any(amap[v.anchor].identity!=v.identity or bmap[v.anchor].identity!=v.identity for v in pt):return result('target_identity_not_observed',plan,tgt)
    gp=_groups(tuple((amap[v.anchor],bmap[v.anchor],v)for v in pt),selected);k=len(chosen)
    if set(gp[:k])&set(gp[k:]):return result('target_fit_cal_dependency',plan,tgt)
    if len(set(gp[:k]))<rank+3 or len(set(gp[k:]))<2:return result('insufficient_independent_groups',plan,tgt)
    av=np.asarray([amap[v.anchor].coordinate for v in selected]);bv=np.asarray([bmap[v.anchor].coordinate for v in selected]);yv=np.asarray([v.coordinate for v in pt])
    try:family,ms=fit_multichart(av[:k],bv[:k],yv[:k],np.asarray(gp[:k]),rank=rank)
    except ValueError:return result('observed_rank_insufficient',plan,tgt)
    keep=tuple(v.anchor for v in selected);sa,sb,st=(_support_region(r,keep)for r in (a,b,t));w=weights(np.asarray(gp[k:]));out=[]
    for name,m in family.items():
        cs=tuple((av,bv)[i][k:]for i in m.input_charts);cp=m.overlap(*cs);ct=m.target_overlap(yv[k:]);err=np.linalg.norm(cp-ct,axis=1);base=float(w@np.sum(ct**2,axis=1));total=float(w@np.sum(((yv[k:]-m.target_mean)/m.target_scale)**2,axis=1));coverage=base/max(total,1e-12);gain=1-float(w@(err**2))/max(base,1e-12)
        good=coverage>=min_coverage and float(np.max(err))<=tolerance and gain>=.05
        proof=MultiMapProof(src.namespace,(sa,sb),st,m,tuple(v.anchor for v in chosen),tuple(v.anchor for v in cal),
            tuple(v.caller_group for v in selected),gp[:k],gp[k:],name,rank,tolerance,min_coverage)if good else None
        out.append(MultiModelOutcome(name,'partial_overlap_candidate'if good else 'independent_cal_refused',proof,float(np.max(err)),coverage,gain,m.map_bytes,m.fit_loss))
    return result('candidates_available'if any(v.proof for v in out)else 'all_cal_refused',plan,tgt,tuple(out),ms)



def _model_equal(a,b):
    fields=('kind','input_charts','input_widths','fractions','alpha','fit_loss')
    return type(a)is MultiChartMap and type(b)is MultiChartMap and all(getattr(a,k)==getattr(b,k)for k in fields) and all(
        getattr(a,k).shape==getattr(b,k).shape and getattr(a,k).tobytes()==getattr(b,k).tobytes()for k in
        ('source_mean','source_scale','target_mean','target_scale','basis','matrix','translation'))

@dataclass(frozen=True)
class MultiProjectionBatch:
    status:str
    points:tuple[MultiProjection,...]=()
    hkb_calls:int=0
    hkb_inspected:int=0
    refit_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)


def project_multichart_batch_current(body,proof,queries):
    if (type(body)is not KnowledgeBody or type(proof)is not MultiMapProof or body._owner.namespace!=proof.namespace
        or type(queries)is not tuple or not queries or any(type(q)is not MultiQuery for q in queries)
        or len({q.anchor for q in queries})!=len(queries)):
        return MultiProjectionBatch('foreign_or_invalid_proof')
    regions=(*proof.source_support,proof.target_support)
    if len(regions)!=3 or any(type(r)is not Region for r in regions)or len({r.spec.key for r in regions})!=3:return MultiProjectionBatch('invalid_support')
    anchors=(*proof.fit_anchors,*proof.cal_anchors);n=len(proof.fit_anchors)
    if (len(set(anchors))!=len(anchors)or len(anchors)!=len(proof.caller_groups)or set(anchors)&{q.anchor for q in queries}
        or not np.isfinite(proof.tolerance)or proof.tolerance<=0 or not 0<proof.min_coverage<=1):return MultiProjectionBatch('invalid_partition')
    # Reject an expanded or caller-forged support before any read; there
    # must not be a hidden HELD target packet or unrelated receipt.
    for r in regions:
        evidence={e.packet for p in r.points for e in p.evidence}
        if set(p.anchor for p in r.points)!=set(anchors)or len(r.points)!=len(anchors)or evidence!=set(v.packet for v in r.receipts)or evidence!=set(r.spec.packets):
            return MultiProjectionBatch('invalid_exact_support_scope')
    current=extract(body,tuple(v.spec for v in regions));calls=current.hkb_calls;ins=current.hkb_inspected
    if any(not exact_region_equal(v,current.region(v.spec.key))for v in regions):return MultiProjectionBatch('stale_support',hkb_calls=calls,hkb_inspected=ins)
    # Refit from exactly current typed support; neither matching numeric
    # digest nor a caller-crafted model/proof grants geometric authority.
    try:
        ps=tuple(tuple(r.point(k)for k in anchors)for r in regions)
        if any(len({v.identity for v in row})!=1 for row in zip(*ps,strict=True)):raise ValueError('identity')
        groups=_groups(tuple(zip(*ps,strict=True)),tuple(MultiAnchor(k,b'',b'',b'',g)for k,g in zip(anchors,proof.caller_groups,strict=True)))
        if groups[:n]!=proof.fit_components or groups[n:]!=proof.cal_components or set(groups[:n])&set(groups[n:])or len(set(groups[n:]))<2:raise ValueError('partition')
        av,bv,yv=(np.asarray([p.coordinate for p in row])for row in ps)
        fam,refit=fit_multichart(av[:n],bv[:n],yv[:n],np.asarray(groups[:n]),rank=proof.rank);m=fam[proof.model_name]
        if not _model_equal(m,proof.model):return MultiProjectionBatch('forged_or_changed_model',hkb_calls=calls,hkb_inspected=ins,refit_ms=refit)
        cs=tuple((av,bv)[i][n:]for i in m.input_charts);cp=m.overlap(*cs);ct=m.target_overlap(yv[n:]);err=np.linalg.norm(cp-ct,axis=1);w=weights(np.asarray(groups[n:]));base=float(w@np.sum(ct**2,axis=1));total=float(w@np.sum(((yv[n:]-m.target_mean)/m.target_scale)**2,axis=1))
        if base/max(total,1e-12)<proof.min_coverage or float(np.max(err))>proof.tolerance or 1-float(w@(err**2))/max(base,1e-12)<.05:
            return MultiProjectionBatch('independent_cal_refused',hkb_calls=calls,hkb_inspected=ins,refit_ms=refit)
    except (ValueError,TypeError,KeyError,AttributeError):return MultiProjectionBatch('invalid_support_refit',hkb_calls=calls,hkb_inspected=ins)
    specs=(replace(proof.source_support[0].spec,packets=tuple(q.source_a for q in queries)),replace(proof.source_support[1].spec,packets=tuple(q.source_b for q in queries)))
    try:read=extract(body,specs)
    except ValueError:return MultiProjectionBatch('wrong_query_context',hkb_calls=calls,hkb_inspected=ins,refit_ms=refit)
    calls+=read.hkb_calls;ins+=read.hkb_inspected;pa=_matched(read.region(specs[0].key),queries,'source_a');pb=_matched(read.region(specs[1].key),queries,'source_b')
    if pa is None or pb is None or any(a.identity!=b.identity for a,b in zip(pa,pb,strict=True)):
        return MultiProjectionBatch('query_source_not_observed',hkb_calls=calls,hkb_inspected=ins,refit_ms=refit)
    points=[];support_points=tuple(p for r in regions for p in r.points)
    for a,b in zip(pa,pb,strict=True):
        z=m.overlap(*tuple(np.asarray((a,b)[i].coordinate)for i in m.input_charts));p=(a,b,*support_points)
        points.append(MultiProjection('partial_overlap_candidate',tuple(map(float,z)),tuple(tuple(map(float,v))for v in m.basis),tuple(map(float,m.target_mean)),tuple(map(float,m.target_scale)),m.unknown_target_rank,
            tuple(sorted({pin for v in p for pin in v.pins})),tuple(sorted({role for v in p for role in v.roles}))))
    return MultiProjectionBatch('candidate_only',tuple(points),calls,ins,refit)


def project_multichart_current(body,proof,query):
    q=project_multichart_batch_current(body,proof,(query,))
    return replace(q.points[0],hkb_calls=q.hkb_calls,hkb_inspected=q.hkb_inspected,refit_ms=q.refit_ms)if q.points else MultiProjection(q.status,hkb_calls=q.hkb_calls,hkb_inspected=q.hkb_inspected,refit_ms=q.refit_ms)
