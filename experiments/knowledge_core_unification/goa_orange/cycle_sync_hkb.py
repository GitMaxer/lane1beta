"""Read-only actual HKB boundary for explicit three-chart synchronization.

Only caller supplied paired FIT and complete independent CAL packets read.
No missing third FIT observation reconstructed, no graph expansion. Exact
current support refit before numerically candidate direct source→target.
"""
from __future__ import annotations
from dataclasses import dataclass,field,replace
from time import perf_counter
import numpy as np
from .cross_space import Region,RegionSpec,extract
from .exact_scope import exact_region_equal
from .cycle_sync import PairedOverlap,prepare_pairs,fit_family,fit_gpa,fit_spectral,select_ridge_sync,SharedSync,EDGES,DIRECTIONS
from ..hkb.contract import Query
from ..hkb.body import KnowledgeBody

@dataclass(frozen=True)
class PairedAnchor:
    edge:tuple[int,int]
    anchor:str
    left:bytes
    right:bytes
    caller_group:int

@dataclass(frozen=True)
class CalibrationAnchor:
    anchor:str
    packets:tuple[bytes,bytes,bytes]
    caller_group:int

@dataclass(frozen=True)
class SyncQuery:
    anchor:str
    packet:bytes

@dataclass(frozen=True)
class SyncProof:
    namespace:str
    support:tuple[Region,...]
    pairs:tuple[PairedAnchor,...]
    cal:tuple[CalibrationAnchor,...]
    model:SharedSync
    routes:tuple[tuple[int,int],...]
    tolerance:float
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class SyncAcquisition:
    status:str
    proofs:tuple[SyncProof,...]=()
    fit_rows:tuple[int,...]=()
    fit_groups:int=0
    cal_groups:int=0
    hkb_calls:int=0
    hkb_inspected:int=0
    receipt_bytes:int=0
    fit_ms:float=0.
    failures:tuple=()
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class SyncProjection:
    status:str
    latent:tuple[float,...]=()
    numerical_target_candidate:tuple[float,...]=()
    pins:tuple=()
    roles:tuple=()
    hkb_calls:int=0
    hkb_inspected:int=0
    refit_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)


def _inventory(specs,pairs,cal):
    if len(specs)!=3 or len({s.key for s in specs})!=3 or len({s.scope for s in specs})!=1 or any(type(s)is not RegionSpec for s in specs):raise ValueError('explicit local chart specs')
    if any(type(p)is not PairedAnchor or p.edge not in EDGES or type(p.caller_group)is not int for p in pairs)or any(type(p)is not CalibrationAnchor or type(p.caller_group)is not int or len(p.packets)!=3 for p in cal):raise ValueError('explicit pair/CAL inventory')
    if len(set((p.edge,p.anchor)for p in pairs))!=len(pairs)or len(set(p.anchor for p in cal))!=len(cal)or set(p.anchor for p in pairs)&set(p.anchor for p in cal):raise ValueError('disjoint FIT/CAL anchor identities')
    by=[{}for _ in range(3)];groups={}
    for p in (*pairs,*cal):
        if p.anchor in groups and groups[p.anchor]!=p.caller_group:raise ValueError('conflicting caller group')
        groups[p.anchor]=p.caller_group
        rows=zip(p.edge,(p.left,p.right),strict=True)if type(p)is PairedAnchor else enumerate(p.packets)
        for i,raw in rows:
            q=Query.parse(raw);s=specs[i]
            if (q.scope,q.context,q.time)!=(s.scope,s.context,s.time)or len(q.orientations)!=1:raise ValueError('typed inventory context')
            canonical=q.wire()
            if p.anchor in by[i] and by[i][p.anchor]!=canonical:raise ValueError('same chart/anchor conflicting query')
            by[i][p.anchor]=canonical
    for d in by:
        if len(set(d.values()))!=len(d):raise ValueError('ambiguous canonical packet')
    return by,groups


def _observations(regions,pairs,cal):
    by,groups=_inventory(tuple(r.spec for r in regions),pairs,cal);points=[];witness={k:{('caller',v)}for k,v in groups.items()};identity={}
    for i,r in enumerate(regions):
        points.append({p.anchor:p for p in r.points})
        for k,raw in by[i].items():
            p=points[i].get(k)
            if p is None or raw not in {e.packet for e in p.evidence}:raise ValueError('exact chart observation not admitted')
            if k in identity and identity[k]!=p.identity:raise ValueError('pair identity mismatch')
            identity[k]=p.identity;witness[k]|={('actual',pin[2])for pin in p.pins}
    keys=sorted(groups);parent=list(range(len(keys)));seen={}
    def root(i):
        while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,k in enumerate(keys):
        for g in witness[k]:
            if g in seen:
                x,y=root(i),root(seen[g]);parent[max(x,y)]=min(x,y)
            else:seen[g]=i
    gmap={k:root(i)for i,k in enumerate(keys)};fg={gmap[p.anchor]for p in pairs};cg={gmap[p.anchor]for p in cal}
    if fg&cg or len(fg)<4 or len(cg)<2:raise ValueError('independent source FIT/CAL groups not available')
    overlap=[]
    for i,j in EDGES:
        pp=[p for p in pairs if p.edge==(i,j)];a=tuple(p.anchor for p in pp)
        overlap.append(PairedOverlap((i,j),a,np.asarray([gmap[k]for k in a]),np.asarray([points[i][k].coordinate for k in a]),np.asarray([points[j][k].coordinate for k in a])))
    C=tuple(np.asarray([points[i][p.anchor].coordinate for p in cal])for i in range(3))
    return tuple(overlap),C,len(fg),len(cg)


def _routes(model,C,tol):
    return tuple((i,j)for i,j in DIRECTIONS if float(np.max(np.linalg.norm((model.predict(i,j,C[i])-C[j])/model.scales[j],axis=1)))<=tol)


def fit_sync_hkb(body,specs,pairs,cal,tolerance=.05):
    if type(body)is not KnowledgeBody or not np.isfinite(tolerance)or tolerance<=0:raise ValueError('explicit owner/CAL policy')
    by,_=_inventory(specs,pairs,cal)
    # Only inventory packets in actual source spec may be read.
    if any(not set(d.values())<=set(Query.parse(p).wire()for p in s.packets)for d,s in zip(by,specs,strict=True)):raise ValueError('inventory packet not supplied')
    atlas=extract(body,tuple(replace(s,packets=tuple(sorted(d.values())))for s,d in zip(specs,by,strict=True)));regions=tuple(atlas.region(s.key)for s in specs)
    try:overlap,C,ng,nc=_observations(regions,pairs,cal);prep,models,fail,ms=fit_family(overlap)
    except ValueError as e:return SyncAcquisition('inventory_or_rank_refused',hkb_calls=atlas.hkb_calls,hkb_inspected=atlas.hkb_inspected,receipt_bytes=atlas.receipt_bytes,failures=(str(e),))
    proofs=[]
    for name,m in models.items():
        if not isinstance(m,SharedSync):continue
        routes=_routes(m,C,tolerance)
        if routes:proofs.append(SyncProof(atlas.namespace,regions,pairs,cal,m,routes,tolerance))
    return SyncAcquisition('candidate_available'if proofs else 'independent_cal_refused',tuple(proofs),prep.inventory_rows,ng,nc,atlas.hkb_calls,atlas.hkb_inspected,atlas.receipt_bytes,ms,tuple(sorted(fail.items())))


def _model_equal(a,b):
    return (type(a)is SharedSync and type(b)is SharedSync and a.kind==b.kind and a.fraction==b.fraction and a.iterations==b.iterations
            and all(x.shape==y.shape and x.tobytes()==y.tobytes()for k in ('matrices','offsets','means','scales')for x,y in zip(getattr(a,k),getattr(b,k),strict=True)))


@dataclass(frozen=True)
class CurrentSyncQualification:
    status:str
    model:SharedSync|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    receipt_bytes:int=0
    refit_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)


def qualify_sync_current(body,proof):
    """One call-local exact support reread/refit. No query or target read.

    This is numerical preparation, not a persistent authority lease. A later
    reader must requalify against the actual owner. Caller serializes owner
    writes for the duration of a complete current operation.
    """
    if type(body)is not KnowledgeBody or type(proof)is not SyncProof or body._owner.namespace!=proof.namespace:
        return CurrentSyncQualification('invalid_or_unqualified_route')
    if len(proof.support)!=3 or any(type(r)is not Region for r in proof.support):return CurrentSyncQualification('invalid_support')
    try:by,_=_inventory(tuple(r.spec for r in proof.support),proof.pairs,proof.cal)
    except ValueError:return CurrentSyncQualification('invalid_support_inventory')
    for r,d in zip(proof.support,by,strict=True):
        if set(r.spec.packets)!=set(d.values())or set(p.anchor for p in r.points)!=set(d)or set(v.packet for v in r.receipts)!=set(d.values()):return CurrentSyncQualification('invalid_exact_support_scope')
    current=extract(body,tuple(r.spec for r in proof.support));calls=current.hkb_calls;ins=current.hkb_inspected;bb=current.receipt_bytes
    if any(not exact_region_equal(r,current.region(r.spec.key))for r in proof.support):return CurrentSyncQualification('stale_support',hkb_calls=calls,hkb_inspected=ins,receipt_bytes=bb)
    try:
        start=perf_counter();overlap,C,_,_=_observations(proof.support,proof.pairs,proof.cal);prep=prepare_pairs(overlap)
        builders={'gpa':lambda:fit_gpa(prep),'spectral':lambda:fit_spectral(prep),'ridge_sync':lambda:select_ridge_sync(overlap,prep)}
        m=builders[proof.model.kind]();ms=1000*(perf_counter()-start)
    except (ValueError,KeyError):return CurrentSyncQualification('refit_refused',hkb_calls=calls,hkb_inspected=ins,receipt_bytes=bb)
    if not _model_equal(m,proof.model)or _routes(m,C,proof.tolerance)!=proof.routes:return CurrentSyncQualification('forged_or_changed_model',hkb_calls=calls,hkb_inspected=ins,receipt_bytes=bb,refit_ms=ms)
    return CurrentSyncQualification('current_support',m,calls,ins,bb,ms)


def project_sync_current(body,proof,source,target,query):
    if type(body)is not KnowledgeBody or type(proof)is not SyncProof or body._owner.namespace!=proof.namespace or type(query)is not SyncQuery or (source,target)not in proof.routes:
        return SyncProjection('invalid_or_unqualified_route')
    if query.anchor in {v.anchor for v in (*proof.pairs,*proof.cal)}:return SyncProjection('query_not_disjoint')
    current=qualify_sync_current(body,proof);calls=current.hkb_calls;ins=current.hkb_inspected;ms=current.refit_ms
    if current.status!='current_support':return SyncProjection(current.status,hkb_calls=calls,hkb_inspected=ins,refit_ms=ms)
    m=current.model;spec=replace(proof.support[source].spec,packets=(query.packet,))
    try:q=extract(body,(spec,))
    except ValueError:return SyncProjection('query_not_observed',hkb_calls=calls,hkb_inspected=ins,refit_ms=ms)
    try:p=q.region(spec.key).point(query.anchor)
    except KeyError:return SyncProjection('query_not_observed',hkb_calls=calls+q.hkb_calls,hkb_inspected=ins+q.hkb_inspected,refit_ms=ms)
    if Query.parse(query.packet).wire()not in {v.packet for v in p.evidence}:return SyncProjection('query_not_observed',hkb_calls=calls+q.hkb_calls,hkb_inspected=ins+q.hkb_inspected,refit_ms=ms)
    x=np.asarray(p.coordinate);latent=((x-m.means[source])/m.scales[source])@m.matrices[source]+m.offsets[source];target_candidate=m.predict(source,target,x);points=(p,*(v for r in proof.support for v in r.points))
    return SyncProjection('numeric_candidate_only',tuple(map(float,latent)),tuple(map(float,target_candidate)),tuple(sorted({pin for v in points for pin in v.pins})),tuple(sorted({role for v in points for role in v.roles})),calls+q.hkb_calls,ins+q.hkb_inspected,ms)
