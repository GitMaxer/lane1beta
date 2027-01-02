"""Read-only current two-chart phase orientation. Coordinates are observed;
normalization intentionally drops amplitude; numerical candidates are not facts."""
from dataclasses import dataclass,field,replace
import numpy as np
from .cross_space import Region,RegionSpec,extract
from .exact_scope import exact_region_equal
from .phase_alignment import PhaseMap,fit_orientation
from ..hkb.contract import Query
from ..hkb.body import KnowledgeBody

@dataclass(frozen=True)
class PhaseAnchor:
    anchor:str
    packets:tuple[bytes,bytes]
    group:int

@dataclass(frozen=True)
class PhaseProof:
    namespace:str
    support:tuple[Region,Region]
    fit:tuple[PhaseAnchor,...]
    cal:tuple[PhaseAnchor,...]
    permute:bool
    tolerance:float
    model:PhaseMap
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class PhaseResult:
    status:str
    proof:PhaseProof|None=None
    candidate:tuple[complex,...]=()
    hkb_calls:int=0
    receipt_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def _inventory(specs,fit,cal):
    if len(specs)!=2 or any(type(s)is not RegionSpec for s in specs) or specs[0].key==specs[1].key or specs[0].scope!=specs[1].scope or specs[0].time!=specs[1].time or specs[0].labels!=specs[1].labels:raise ValueError('explicit paired chart specs')
    rows=(*fit,*cal)
    if any(type(p)is not PhaseAnchor or len(p.packets)!=2 or type(p.group)is not int for p in rows)or len(set(p.anchor for p in rows))!=len(rows):raise ValueError('explicit distinct paired anchor inventory')
    by=[{},{}]
    for p in rows:
        for i,raw in enumerate(p.packets):
            s=specs[i];q=Query.parse(raw)
            if (q.scope,q.context,q.time)!=(s.scope,s.context,s.time)or len(q.orientations)!=1:raise ValueError('wrong typed scope')
            by[i][p.anchor]=q.wire()
    if any(len(set(d.values()))!=len(rows)for d in by):raise ValueError('duplicate chart query')
    return by

def _phase(p):
    z=np.asarray(p.coordinate,dtype=float)
    if z.ndim!=1 or len(z)%2 or not len(z):raise ValueError('phase pair width')
    a=z[::2]+1j*z[1::2]
    if not np.isfinite(a).all() or np.any(abs(a)<1e-8):raise ValueError('phase undefined at origin')
    return a/abs(a)

def _fit(regions,fit,cal,permute,tol):
    by=_inventory(tuple(r.spec for r in regions),fit,cal);xs=[[],[]];witness=[]
    for p in (*fit,*cal):
        pins={('caller',p.group)};ident=[]
        for i,r in enumerate(regions):
            point=r.point(p.anchor)
            if by[i][p.anchor]not in {v.packet for v in point.evidence}:raise ValueError('pair packet absent')
            ident.append(point.identity);xs[i].append(_phase(point));pins|={('actual',pin[2])for pin in point.pins}
        if ident[0]!=ident[1]:raise ValueError('pair identity mismatch')
        witness.append(pins)
    # Caller groups may not split shared actual witness provenance.
    parent=list(range(len(witness)));seen={}
    def root(i):
        while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,ss in enumerate(witness):
        for k in ss:
            if k in seen:
                a,b=root(i),root(seen[k]);parent[max(a,b)]=min(a,b)
            else:seen[k]=i
    g=np.asarray([root(i)for i in range(len(witness))]);n=len(fit);F=set(g[:n]);C=set(g[n:])
    if len(F)<4 or len(C)<2 or F&C:raise ValueError('independent source witness groups unavailable')
    x,y=map(np.asarray,xs);model=fit_orientation(x[:n],y[:n],g[:n],permute=permute)
    if np.max(abs(model.apply(x[n:])-y[n:]))>tol:return None
    return model

def fit_phase_current(body,specs,fit,cal,*,permute=False,tolerance=.05):
    if type(body)is not KnowledgeBody or type(permute)is not bool or not np.isfinite(tolerance)or not 0<tolerance<=2:raise ValueError('invalid phase policy')
    fit,cal=tuple(fit),tuple(cal);by=_inventory(specs,fit,cal)
    if any(not set(d.values())<=set(Query.parse(p).wire()for p in s.packets)for d,s in zip(by,specs,strict=True)):raise ValueError('unsupplied source packet')
    a=extract(body,tuple(replace(s,packets=tuple(sorted(d.values())))for s,d in zip(specs,by,strict=True)));regions=tuple(a.region(s.key)for s in specs)
    try:m=_fit(regions,fit,cal,permute,tolerance)
    except (ValueError,KeyError):return PhaseResult('inventory_or_phase_refused',hkb_calls=a.hkb_calls,receipt_bytes=a.receipt_bytes)
    if m is None:return PhaseResult('independent_cal_refused',hkb_calls=a.hkb_calls,receipt_bytes=a.receipt_bytes)
    return PhaseResult('candidate_available',PhaseProof(a.namespace,regions,fit,cal,permute,tolerance,m),hkb_calls=a.hkb_calls,receipt_bytes=a.receipt_bytes)

def project_phase_current(body,proof,anchor,packet):
    if type(body)is not KnowledgeBody or type(proof)is not PhaseProof or body._owner.namespace!=proof.namespace:return PhaseResult('invalid_owner')
    if type(proof.permute)is not bool or not np.isfinite(proof.tolerance)or not 0<proof.tolerance<=2:return PhaseResult('invalid_policy')
    if len(proof.support)!=2 or any(type(r)is not Region for r in proof.support):return PhaseResult('invalid_support')
    if anchor in {p.anchor for p in (*proof.fit,*proof.cal)}:return PhaseResult('query_not_disjoint')
    try:by=_inventory(tuple(r.spec for r in proof.support),proof.fit,proof.cal)
    except ValueError:return PhaseResult('invalid_inventory')
    if any(set(r.spec.packets)!=set(d.values())or set(p.anchor for p in r.points)!=set(d)or set(v.packet for v in r.receipts)!=set(d.values())for r,d in zip(proof.support,by,strict=True)):return PhaseResult('invalid_exact_support_scope')
    a=extract(body,tuple(r.spec for r in proof.support));calls=a.hkb_calls;bb=a.receipt_bytes
    if any(not exact_region_equal(r,a.region(r.spec.key))for r in proof.support):return PhaseResult('stale_support',hkb_calls=calls,receipt_bytes=bb)
    try:m=_fit(proof.support,proof.fit,proof.cal,proof.permute,proof.tolerance)
    except (ValueError,KeyError):return PhaseResult('refit_refused',hkb_calls=calls,receipt_bytes=bb)
    if m is None or m!=proof.model:return PhaseResult('forged_or_changed_model',hkb_calls=calls,receipt_bytes=bb)
    try:
        # Exact source packet only; no target held packet read.
        s=replace(proof.support[0].spec,packets=(packet,));q=extract(body,(s,));calls+=q.hkb_calls;bb+=q.receipt_bytes;p=q.region(s.key).point(anchor)
        if Query.parse(packet).wire()not in {v.packet for v in p.evidence}:raise ValueError('query absent')
        candidate=tuple(m.apply(_phase(p)[None,:])[0])
    except (ValueError,KeyError):return PhaseResult('query_not_observed',hkb_calls=calls,receipt_bytes=bb)
    return PhaseResult('numeric_candidate_only',candidate=candidate,hkb_calls=calls,receipt_bytes=bb)
