"""Current source-qualified explicit trainable chart composition adapter.

Fits only caller-supplied observed rows in explicit ordered charts.
Requalifies exact support/CAL against actual HKB before each query.
Learned full coordinates are numerical predictions, not verified facts.
"""
from dataclasses import dataclass,field,replace
from time import perf_counter
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode
from .cross_space import RegionSpec,Region,extract
from .exact_scope import exact_region_equal,exact_region_sha
from .support_composition import ChartRows,ChartComposition,fit_composition

@dataclass(frozen=True)
class ChartAnchor:
    anchor:str
    caller_group:int
    packets:tuple # explicit (chart_index, packet) pairs

@dataclass(frozen=True)
class CompQuery:
    anchor:str
    packet:bytes

@dataclass(frozen=True)
class CompositionProof:
    namespace:str
    route:tuple[int,...]
    support:tuple[Region,...] # route order only
    fit:tuple[ChartAnchor,...]
    cal:tuple[ChartAnchor,...]
    model:ChartComposition
    mode:str
    kind:str
    rank:int
    seed:int
    tolerance:float
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class CompositionAcquisition:
    status:str
    proof:CompositionProof|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    receipt_bytes:int=0
    fit_ms:float=0.
    fit_groups:int=0
    cal_groups:int=0
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class CompositionProjection:
    status:str
    numerical_target_prediction:tuple=()
    pins:tuple=()
    roles:tuple=()
    hkb_calls:int=0
    hkb_inspected:int=0
    receipt_bytes:int=0
    refit_ms:float=0.
    route:tuple=()
    model_sha:str|None=None
    support_sha:tuple=()
    query_sha:str|None=None
    decision_sha:str|None=None
    execution_permitted:bool=field(default=False,init=False)

def _inventory(specs,route,fit,cal):
    if (type(specs)is not tuple or type(route)is not tuple or len(specs)!=len(route)or not 2<=len(route)<=8 or len(set(route))!=len(route)
        or any(type(i)is not int or not 0<=i<=7 for i in route)or any(type(s)is not RegionSpec for s in specs)
        or len({s.key for s in specs})!=len(specs)or len({(s.scope,s.time,s.labels)for s in specs})!=1):
        raise ValueError('explicit compatible typed chart specs')
    if type(fit)is not tuple or type(cal)is not tuple or not fit or not cal or any(type(v)is not ChartAnchor or type(v.anchor)is not str or not v.anchor or type(v.caller_group)is not int or type(v.packets)is not tuple for v in (*fit,*cal)):
        raise ValueError('explicit FIT/CAL anchor inventory')
    if len({v.anchor for v in (*fit,*cal)})!=len(fit)+len(cal):raise ValueError('disjoint exact FIT/CAL anchors')
    by={i:{}for i in route};smap=dict(zip(route,specs,strict=True));roles=set()
    for entry in (*fit,*cal):
        if any(type(p)is not tuple or len(p)!=2 or type(p[0])is not int or p[0]not in by or type(p[1])is not bytes for p in entry.packets):raise ValueError('explicit observed packet inventory')
        ids={i for i,_ in entry.packets}
        if len(ids)!=len(entry.packets)or len(ids)<2 or entry in cal and ids!=set(route):raise ValueError('incomplete or duplicated explicit chart observation')
        for i,raw in entry.packets:
            q=Query.parse(raw);s=smap[i]
            if (q.scope,q.context,q.time)!=(s.scope,s.context,s.time)or len(q.orientations)!=1 or q.uncertain:raise ValueError('typed inventory context')
            o=q.orientations[0];roles.add((o.predicate,o.from_role,o.to_role))
            if o.confidence<=0:raise ValueError('uncertain role')
            by[i][entry.anchor]=q.wire()
    if len(roles)!=1 or any(len(set(v.values()))!=len(v)for v in by.values()):raise ValueError('ambiguous exact role/inventory')
    return by

def _observations(regions,route,fit,cal):
    by=_inventory(tuple(r.spec for r in regions),route,fit,cal)
    observed={i:{p.anchor:p for p in r.points}for i,r in zip(route,regions,strict=True)}
    allentries=(*fit,*cal);witness={v.anchor:{('caller',v.caller_group)}for v in allentries};identity={}
    for i,region in zip(route,regions,strict=True):
        if set(observed[i])!=set(by[i]):raise ValueError('exact selected chart row not observed')
        for k,raw in by[i].items():
            p=observed[i][k]
            if raw not in {e.packet for e in p.evidence}:raise ValueError('exact packet/frame association mismatch')
            if k in identity and identity[k]!=p.identity:raise ValueError('anchor identity mismatch')
            identity[k]=p.identity;witness[k].update(('actual',pin[2])for pin in p.pins)
    # Union caller and actual source-group dependencies. Repeated actual
    # group across multiple nominal anchors remains one independent group.
    keys=sorted(witness);parent=list(range(len(keys)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,k in enumerate(keys):
        for g in witness[k]:
            if g in seen:
                x,y=root(i),root(seen[g]);parent[max(x,y)]=min(x,y)
            else:seen[g]=i
    gmap={k:root(i)for i,k in enumerate(keys)};fg={gmap[v.anchor]for v in fit};cg={gmap[v.anchor]for v in cal}
    if fg&cg or len(fg)<3 or len(cg)<2:raise ValueError('independent source FIT/CAL support absent')
    width=2*len(regions[0].spec.labels);charts=[]
    for i in range(max(route)+1):
        entries=tuple(v.anchor for v in fit if i in by and v.anchor in by[i])
        charts.append(ChartRows(entries,tuple(gmap[k]for k in entries),np.asarray([observed[i][k].coordinate for k in entries],float).reshape(-1,width)))
    C={i:np.asarray([observed[i][v.anchor].coordinate for v in cal])for i in route}
    return tuple(charts),C,len(fg),len(cg)

def _cal_ok(model,C,tolerance):
    pred=model.predict(C[model.route[0]]);truth=C[model.route[-1]]
    return float(np.max(np.linalg.norm(pred-truth,axis=1)))<=tolerance

def _current_spec(specs,route,fit,cal):
    by=_inventory(specs,route,fit,cal)
    out=[]
    for i,s in zip(route,specs,strict=True):
        allowed={Query.parse(p).wire()for p in s.packets}
        if not set(by[i].values())<=allowed:raise ValueError('packet not in explicit chart spec')
        out.append(replace(s,packets=tuple(sorted(by[i].values()))))
    return tuple(out)

def acquire_composition_hkb(body,specs,route,fit,cal,*,mode='common',kind='affine',rank=2,seed=0,tolerance=.02):
    if type(body)is not KnowledgeBody or type(tolerance)not in (float,int)or not np.isfinite(tolerance)or tolerance<=0 or type(rank)is not int or not 1<=rank<=128 or type(seed)is not int:return CompositionAcquisition('invalid_policy')
    try:scope=_current_spec(specs,route,fit,cal)
    except (ValueError,TypeError,AttributeError):return CompositionAcquisition('invalid_support_inventory')
    journal=len(body._journal);atlas=extract(body,scope);regions=tuple(atlas.region(s.key)for s in scope);t=perf_counter();cost=dict(hkb_calls=atlas.hkb_calls,hkb_inspected=atlas.hkb_inspected,receipt_bytes=atlas.receipt_bytes)
    try:charts,C,fg,cg=_observations(regions,route,fit,cal);m=fit_composition(charts,route,mode,kind,rank=rank,seed=seed)
    except (ValueError,np.linalg.LinAlgError):return CompositionAcquisition('inventory_or_fit_refused',**cost)
    ms=(perf_counter()-t)*1000
    if len(body._journal)!=journal:return CompositionAcquisition('group_or_owner_changed',**cost,fit_ms=ms)
    if not _cal_ok(m,C,tolerance):return CompositionAcquisition('independent_cal_refused',**cost,fit_ms=ms,fit_groups=fg,cal_groups=cg)
    return CompositionAcquisition('reported_prediction_model_only',CompositionProof(atlas.namespace,route,regions,fit,cal,m,mode,kind,rank,seed,tolerance),**cost,fit_ms=ms,fit_groups=fg,cal_groups=cg)

def _model_equal(a,b):
    if type(a)is not ChartComposition or type(b)is not ChartComposition or (a.route,a.support_kind,a.common_ids,a.common_groups,a.observed_rows,a.paired_rows)!=(b.route,b.support_kind,b.common_ids,b.common_groups,b.observed_rows,b.paired_rows)or len(a.maps)!=len(b.maps):return False
    try:
        for x,y in zip(a.maps,b.maps,strict=True):
            if type(x)is not type(y)or (x.kind,x.alpha,x.fit_ids,x.fit_groups)!=(y.kind,y.alpha,y.fit_ids,y.fit_groups):return False
            for k in ('left','right','bias','fit_target_mean'):
                u,v=getattr(x,k),getattr(y,k)
                if u is None or v is None:
                    if u is not v:return False
                elif type(u)is not np.ndarray or u.shape!=v.shape or u.dtype!=v.dtype or u.tobytes()!=v.tobytes():return False
    except (TypeError,AttributeError,ValueError):return False
    return True

def project_composition_current(body,proof,query):
    if type(body)is not KnowledgeBody or type(proof)is not CompositionProof or body._owner.namespace!=proof.namespace or type(query)is not CompQuery:return CompositionProjection('foreign_or_invalid_proof')
    if type(proof.support)is not tuple or any(type(r)is not Region for r in proof.support)or type(proof.tolerance)not in (float,int)or not np.isfinite(proof.tolerance)or proof.tolerance<=0 or type(proof.rank)is not int or not 1<=proof.rank<=128 or type(proof.seed)is not int or type(proof.fit)is not tuple or type(proof.cal)is not tuple or any(type(v)is not ChartAnchor for v in (*proof.fit,*proof.cal)):return CompositionProjection('invalid_support')
    if type(query.anchor)is not str or not query.anchor or type(query.packet)is not bytes:return CompositionProjection('invalid_query')
    if query.anchor in {v.anchor for v in (*proof.fit,*proof.cal)}:return CompositionProjection('query_not_disjoint')
    try:
        scopes=_current_spec(tuple(r.spec for r in proof.support),proof.route,proof.fit,proof.cal)
        if scopes!=tuple(r.spec for r in proof.support):return CompositionProjection('invalid_exact_support_scope')
        q=Query.parse(query.packet);s=scopes[0]
        if (q.scope,q.context,q.time)!=(s.scope,s.context,s.time)or len(q.orientations)!=1 or q.uncertain:return CompositionProjection('invalid_query_scope')
        o=q.orientations[0];base=Query.parse(scopes[0].packets[0]).orientations[0]
        if o.confidence<=0 or (o.predicate,o.from_role,o.to_role)!=(base.predicate,base.from_role,base.to_role):return CompositionProjection('invalid_query_role')
    except (ValueError,TypeError,AttributeError):return CompositionProjection('invalid_support_inventory')
    journal=len(body._journal);atlas=extract(body,scopes);regions=tuple(atlas.region(s.key)for s in scopes);cost=dict(hkb_calls=atlas.hkb_calls,hkb_inspected=atlas.hkb_inspected,receipt_bytes=atlas.receipt_bytes)
    if any(not exact_region_equal(x,y)for x,y in zip(proof.support,regions,strict=True)):return CompositionProjection('stale_support',**cost)
    t=perf_counter()
    try:charts,C,_,_=_observations(regions,proof.route,proof.fit,proof.cal);m=fit_composition(charts,proof.route,proof.mode,proof.kind,rank=proof.rank,seed=proof.seed)
    except (ValueError,np.linalg.LinAlgError):return CompositionProjection('refit_refused',**cost)
    ms=(perf_counter()-t)*1000
    if not _model_equal(proof.model,m)or not _cal_ok(m,C,proof.tolerance):return CompositionProjection('changed_or_forged_model',**cost,refit_ms=ms)
    qa=extract(body,(replace(scopes[0],packets=(query.packet,)),));qr=qa.region(scopes[0].key)
    cost.update(hkb_calls=atlas.hkb_calls+qa.hkb_calls,hkb_inspected=atlas.hkb_inspected+qa.hkb_inspected,receipt_bytes=atlas.receipt_bytes+qa.receipt_bytes)
    try:p=qr.point(query.anchor)
    except KeyError:return CompositionProjection('query_not_observed',**cost,refit_ms=ms)
    if q.wire()not in {v.packet for v in p.evidence}:return CompositionProjection('query_packet_binding_mismatch',**cost,refit_ms=ms)
    support_points=tuple(v for r in regions for v in r.points)
    if {pin[2]for pin in p.pins}&{pin[2]for v in support_points for pin in v.pins}:return CompositionProjection('query_actual_group_overlaps_support',**cost,refit_ms=ms)
    pred=m.predict(np.asarray(p.coordinate));points=(p,*support_points)
    if len(body._journal)!=journal:return CompositionProjection('group_or_owner_changed',**cost,refit_ms=ms)
    pins=tuple(sorted({q for v in points for q in v.pins}));roles=tuple(sorted({q for v in points for q in v.roles}));value=tuple(map(float,pred));support=tuple(exact_region_sha(r)for r in regions);query_sha=exact_region_sha(qr)
    decision=sha256(encode(dict(version='goa.support-composition-current.v1',namespace=proof.namespace,route=proof.route,model=m.digest,support=support,query=query_sha,pins=pins,roles=roles,prediction=value))).hexdigest()
    return CompositionProjection('numeric_prediction_only',value,pins,roles,**cost,refit_ms=ms,route=proof.route,model_sha=m.digest,support_sha=support,query_sha=query_sha,decision_sha=decision)
