"""Current exact ordered explicit HKB temporal observations and forecast only."""
from dataclasses import dataclass,field,replace
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode
from .cross_space import RegionSpec,extract
from .exact_scope import exact_region_equal,exact_region_sha
from .temporal_atlas import fit_temporal,validate_times

@dataclass(frozen=True)
class TemporalRow:
    group:int
    packets:tuple[bytes,...]

@dataclass(frozen=True)
class TemporalProof:
    namespace:str
    regions:tuple
    fit:tuple
    cal:tuple
    step:int
    kind:str
    tolerance:float
    model_sha:str
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class TemporalDecision:
    status:str
    proof:TemporalProof|None=None
    forecast:tuple=()
    forecast_time:int|None=None
    support_sha:tuple=()
    decision_sha:str|None=None
    hkb_calls:int=0
    receipt_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def _scope(specs,fit,cal,step):
    if type(specs)is not tuple or len(specs)!=3 or any(type(s)is not RegionSpec for s in specs)or len({s.key for s in specs})!=3 or len({(s.scope,s.context,s.labels)for s in specs})!=1:raise ValueError('same typed temporal chart')
    validate_times(tuple(s.time for s in specs),step)
    if type(fit)is not tuple or type(cal)is not tuple or not fit or not cal:raise ValueError('FIT/CAL observed ordered inventory')
    if any(type(r)is not TemporalRow or type(r.group)is not int or type(r.packets)is not tuple or len(r.packets)!=3 or any(type(p)is not bytes for p in r.packets)for r in (*fit,*cal)):raise ValueError('complete explicit observed triple')
    fg,cg={r.group for r in fit},{r.group for r in cal}
    if len(fg)<3 or len(cg)<2 or fg&cg:raise ValueError('independent groups')
    roles=set();out=[]
    for i,s in enumerate(specs):
        pp=tuple(Query.parse(r.packets[i]).wire()for r in (*fit,*cal))
        if len(set(pp))!=len(pp)or not set(pp)<=set(Query.parse(p).wire()for p in s.packets):raise ValueError('exact declared packet inventory')
        for p in pp:
            q=Query.parse(p)
            if (q.scope,q.context,q.time)!=(s.scope,s.context,s.time)or len(q.orientations)!=1 or q.uncertain or q.orientations[0].confidence<=0:raise ValueError('time and role binding')
            o=q.orientations[0];roles.add((o.predicate,o.from_role,o.to_role))
        out.append(replace(s,packets=tuple(sorted(pp))))
    if len(roles)!=1:raise ValueError('consistent explicit role')
    return tuple(out)

def _numeric(regions,fit,cal):
    maps=[{e.packet:p for p in r.points for e in p.evidence}for r in regions];rows=[];ids=set();groups={}
    for v in (*fit,*cal):
        points=tuple(m.get(Query.parse(p).wire())for m,p in zip(maps,v.packets,strict=True))
        if any(p is None for p in points)or len({p.identity for p in points})!=1:raise ValueError('missing or mismatched observed time')
        identity=points[0].identity
        if identity in ids:raise ValueError('duplicate trajectory identity')
        ids.add(identity)
        for p in points:
            for pin in p.pins:
                old=groups.setdefault(pin[2],v.group)
                if old!=v.group:raise ValueError('source groups are not independent')
        rows.append([p.coordinate for p in points])
    x=np.asarray(rows,float)
    return x[:len(fit)],np.asarray([r.group for r in fit]),x[len(fit):],ids,set(groups)

def _fit_current(body,specs,fit,cal,step,kind,tolerance):
    scope=_scope(specs,fit,cal,step);a=extract(body,scope);r=tuple(a.region(s.key)for s in scope);cost=dict(hkb_calls=a.hkb_calls,receipt_bytes=a.receipt_bytes)
    try:
        x,g,c,ids,groups=_numeric(r,fit,cal);m=fit_temporal(x,g,kind)
        if float(np.max(np.linalg.norm(m.predict(c[:,0])-c[:,2],axis=1)))>tolerance:return r,None,ids,groups,cost,'independent_cal_refused'
    except (ValueError,np.linalg.LinAlgError):return r,None,set(),set(),cost,'missing_order_or_support'
    return r,m,ids,groups,cost,'numeric_forecast_model_only'

def acquire_temporal(body,specs,fit,cal,*,step,kind='shared',tolerance=.03):
    if type(body)is not KnowledgeBody or type(tolerance)not in (int,float)or not np.isfinite(tolerance)or tolerance<=0:return TemporalDecision('invalid_policy')
    journal=len(body._journal)
    try:r,m,ids,groups,cost,status=_fit_current(body,specs,fit,cal,step,kind,tolerance)
    except (ValueError,TypeError,AttributeError):return TemporalDecision('invalid_order_inventory')
    if len(body._journal)!=journal:return TemporalDecision('owner_changed',**cost)
    if m is None:return TemporalDecision(status,**cost)
    p=TemporalProof(body._owner.namespace,r,fit,cal,step,kind,float(tolerance),m.digest)
    return TemporalDecision(status,p,support_sha=tuple(exact_region_sha(v)for v in r),**cost)

def forecast_current(body,proof,packet):
    if type(body)is not KnowledgeBody or type(proof)is not TemporalProof or body._owner.namespace!=proof.namespace or type(packet)is not bytes or type(proof.tolerance)not in (int,float)or not np.isfinite(proof.tolerance)or proof.tolerance<=0:return TemporalDecision('invalid_owner_proof')
    journal=len(body._journal)
    try:
        specs=tuple(r.spec for r in proof.regions);s=specs[0];q=Query.parse(packet);base=Query.parse(s.packets[0]);o=q.orientations[0];bo=base.orientations[0]
        if (q.scope,q.context,q.time)!=(s.scope,s.context,s.time)or len(q.orientations)!=1 or q.uncertain or o.confidence<=0 or (o.predicate,o.from_role,o.to_role)!=(bo.predicate,bo.from_role,bo.to_role):raise ValueError('query start time role')
        if _scope(specs,proof.fit,proof.cal,proof.step)!=specs:raise ValueError('scope')
        r,m,ids,groups,cost,status=_fit_current(body,specs,proof.fit,proof.cal,proof.step,proof.kind,proof.tolerance)
    except (ValueError,TypeError,AttributeError,IndexError):return TemporalDecision('invalid_order_or_query')
    if any(not exact_region_equal(a,b)for a,b in zip(proof.regions,r,strict=True)):return TemporalDecision('stale_temporal_support',**cost)
    if m is None or m.digest!=proof.model_sha:return TemporalDecision('changed_or_forged_model',**cost)
    a=extract(body,(replace(s,packets=(packet,)),));qr=a.region(s.key);cost=dict(hkb_calls=cost['hkb_calls']+a.hkb_calls,receipt_bytes=cost['receipt_bytes']+a.receipt_bytes)
    pp=[p for p in qr.points if q.wire()in {e.packet for e in p.evidence}]
    if len(pp)!=1 or pp[0].identity in ids or groups&{p[2]for p in pp[0].pins}:return TemporalDecision('query_not_independent_or_observed',**cost)
    if len(body._journal)!=journal:return TemporalDecision('owner_changed',**cost)
    y=tuple(map(float,m.predict(pp[0].coordinate)));support=tuple(exact_region_sha(v)for v in r);target_time=specs[-1].time
    digest=sha256(encode(dict(version='goa.temporal-forecast.v1',namespace=proof.namespace,model=m.digest,support=support,query=exact_region_sha(qr),forecast=y,forecast_time=target_time))).hexdigest()
    return TemporalDecision('numeric_forecast_only',forecast=y,forecast_time=target_time,support_sha=support,decision_sha=digest,**cost)
