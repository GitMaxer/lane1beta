"""G49: source-current geometry for incomplete product-simplex observations.

Each observed triadic facet lies in the same 2D simplex plane. A missing
facet is an entire simplex, never a zero value or a predicted point. The
distance interval is the exact real-arithmetic extrema over independent
completion of these facets (with a conservative float64 margin). Conflicting
facets/identity/role are refused, not relaxed into unknown. This ranks only
the explicit local packet inventory; no HKB writes, discovery or execution.
"""
from dataclasses import dataclass, field
from hashlib import sha256
import numpy as np
from ..goa_orange.cross_space import RegionSpec, Receipt
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,name


def facet_bounds(query, rows, *, weights=None):
    """Arrays of shape (D,3)/(N,D,3); all-NaN row means missing.
    Weighting is an explicitly supplied advisory diagonal metric, not facts.
    """
    q=np.asarray(query,dtype=np.float64); x=np.asarray(rows,dtype=np.float64)
    if q.ndim!=2 or q.shape[1]!=3 or x.ndim!=3 or x.shape[1:]!=q.shape or not len(x) or not 1<=len(q)<=64:
        raise ValueError('bounded triadic facet arrays required')
    def validate(a):
        known=np.isfinite(a).all(-1); missing=np.isnan(a).all(-1)
        if not (known|missing).all() or (a[known]<0).any() or (a[known]>1).any() or not np.allclose(a[known].sum(-1),1.,rtol=0,atol=1e-10):
            raise ValueError('observed probability simplex or wholly missing facet required')
        return known,np.where(known[...,None],a,0.)
    qk,q=validate(q); xk,x=validate(x)
    w=np.ones(len(q)) if weights is None else np.asarray(weights,dtype=np.float64)
    if w.shape!=(len(q),) or not np.isfinite(w).all() or (w<=0).any() or (w>1e6).any():
        raise ValueError('positive bounded diagonal weights required')
    both=qk[None,:]&xk
    sq=np.sum((x-q)**2,axis=-1)
    # Convex squared distance attains its maximum at a simplex vertex.
    bound_q=1+np.sum(q*q,axis=-1)-2*q.min(axis=-1)
    bound_x=1+np.sum(x*x,axis=-1)-2*x.min(axis=-1)
    upper=np.where(both,sq,np.where(qk[None,:],bound_q,np.where(xk,bound_x,2.)))
    lower=np.where(both,sq,0.)
    lo=lower@w; hi=upper@w
    # Covers usual FP64 summation/rounding and input simplex tolerance;
    # not a formally machine-verified directed-rounding implementation.
    pad=1e-8*np.sum(w)
    return np.maximum(0.,lo-pad),hi+pad,both.sum(-1)


def _bounded_name(value):
    # Precheck character length before UTF-8 conversion to avoid a giant
    # caller-provided identity/namespace allocation. HKB names remain the
    # canonical bounded opaque-name contract (not claimed source identity).
    if type(value)is not str or not 1<=len(value)<=256:raise ValueError('bounded opaque name')
    return name(value)

@dataclass(frozen=True)
class FacetRequest:
    anchor:str
    identity:str
    packet:bytes


@dataclass(frozen=True)
class FacetDistance:
    anchor:str
    identity:str
    lower:float
    upper:float
    shared_facets:int
    frame_sha:str
    query_frame_sha:str
    pins:tuple
    roles:tuple
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class FacetRanking:
    status:str
    rows:tuple=()
    possible:tuple=()
    separated:str|None=None
    refusals:tuple=()
    pairwise_eliminations:tuple=()
    pairwise_comparisons:int=0
    pairwise_status:str="not_requested"
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class FacetBatch:
    namespace:str
    labels:tuple
    weights:tuple
    results:tuple
    hkb_calls:int=0
    hkb_inspected:int=0
    execution_permitted:bool=field(default=False,init=False)


def rank_observed_facets(body, *, namespace, spec, queries, candidates, weights=None, refine_shared_query=False):
    """One bounded live read of the explicit canonical union.
    The caller must serialize this read against HKB writers. Every result
    retains both exact Frame digests and typed roles. No stored authority.
    """
    if type(refine_shared_query)is not bool:raise ValueError('explicit pairwise refinement flag required')
    if type(body)is not KnowledgeBody or type(spec)is not RegionSpec:
        raise ValueError('typed current owner and local region required')
    if type(queries)is not tuple or not 1<=len(queries)<=64 or type(candidates)is not tuple or not 1<=len(candidates)<=4032:
        raise ValueError('bounded explicit query/candidate scope required')
    _bounded_name(namespace)
    all_rows=queries+candidates
    if any(type(r)is not FacetRequest or type(r.anchor)is not str or not r.anchor or type(r.identity)is not str or not r.identity or type(r.packet)is not bytes for r in all_rows):
        raise ValueError('typed expected identity, anchor and packet required')
    for r in all_rows:_bounded_name(r.anchor);_bounded_name(r.identity)
    if len(set(r.anchor for r in queries))!=len(queries) or len(set(r.anchor for r in candidates))!=len(candidates):
        raise ValueError('unique anchors per explicit scope required')
    if sum(len(r.packet)for r in all_rows)>16<<20:raise ValueError('packet budget exceeded')
    if sum(len(p)for p in spec.packets)>16<<20:raise ValueError('region packet budget exceeded')
    w=np.ones(len(spec.labels))if weights is None else np.asarray(weights,dtype=np.float64)
    if w.shape!=(len(spec.labels),) or not np.isfinite(w).all() or (w<=0).any() or (w>1e6).any():
        raise ValueError('positive bounded diagonal weight required')
    w=tuple(map(float,w))
    if body._owner.namespace!=namespace:
        return FacetBatch(namespace,spec.labels,w,tuple(FacetRanking('foreign_namespace') for _ in queries))
    canonical=[]; role=None
    scope_packets={Query.parse(p).wire()for p in spec.packets}
    for r in all_rows:
        q=Query.parse(r.packet); p=q.wire()
        if p not in scope_packets or len(q.orientations)!=1 or q.uncertain or (q.scope,q.context,q.time)!=(spec.scope,spec.context,spec.time):
            raise ValueError('explicit current context and unambiguous single role required')
        o=q.orientations[0]; local=(o.predicate,o.from_role,o.to_role)
        if role is not None and role!=local:raise ValueError('different typed relation role')
        role=local;canonical.append(p)
    # Reject aliases mapped to contradictory expectations before source I/O.
    expectation={}
    for r,p in zip(all_rows,canonical,strict=True):
        expected=(r.anchor,r.identity)
        if p in expectation and expectation[p]!=expected:raise ValueError('contradictory canonical request')
        expectation[p]=expected
    receipts={p:Receipt(p,body.read(p))for p in sorted(expectation)}
    def resolve(r,p):
        receipt=receipts[p]; f=receipt.frame
        if f.query_sha!=sha256(p).hexdigest():return None,'invalid_frame_query'
        if f.status!='observed':return None,f.status
        if (f.anchor,f.identity)!=(r.anchor,r.identity):return None,'wrong_anchor_or_identity'
        fs={entry[0]:entry[1:] for entry in f.facets}
        x=np.full((len(spec.labels),3),np.nan)
        for j,label in enumerate(spec.labels):
            if label not in fs:continue
            status,value,_=fs[label]
            if status=='conflict':return None,'conflicting_facet'
            if status=='observed':x[j]=value
            elif status!='insufficient_evidence':return None,'unknown_facet_status'
        return (x,receipt,sha256(f.wire()).hexdigest()),None
    resolved=[resolve(r,p)for r,p in zip(all_rows,canonical,strict=True)]
    admitted=[]; refused=[]
    for r,(v,why)in zip(candidates,resolved[len(queries):],strict=True):
        if v is None:refused.append((r.anchor,why))
        else:admitted.append((r,v))
    values=np.asarray([v[0]for _,v in admitted]);results=[]
    for q,(v,why)in zip(queries,resolved[:len(queries)],strict=True):
        if v is None:
            results.append(FacetRanking('unqualified_query',refusals=((q.anchor,why),)));continue
        if not admitted:
            results.append(FacetRanking('no_admitted_candidates',refusals=tuple(refused)));continue
        qx,qr,qsha=v
        lo,hi,shared=facet_bounds(qx,values,weights=w)
        rows=tuple(sorted((FacetDistance(r.anchor,r.identity,float(l),float(h),int(n),sha,qsha,tuple(sorted(set(rp.frame.pins)|set(qr.frame.pins))),tuple(sorted({rp.roles,qr.roles})))for (r,(_,rp,sha)),l,h,n in zip(admitted,lo,hi,shared,strict=True)),key=lambda a:(a.lower,a.anchor)))
        best=min(r.upper for r in rows);possible=tuple(r.anchor for r in rows if r.lower<=best)
        elim=(); comparisons=0; refine_status='not_requested'
        if refine_shared_query:
            from .shared_query_bounds import refine_possible
            by_anchor={r.anchor:i for i,(r,_)in enumerate(admitted)}
            rr=refine_possible(qx,values,tuple(by_anchor[k]for k in possible),weights=w)
            possible=tuple(admitted[i][0].anchor for i in rr.possible)
            elim=tuple((admitted[i][0].anchor,admitted[j][0].anchor,u)for i,j,u in rr.eliminations)
            comparisons=rr.comparisons;refine_status=rr.status
        # A refusal anywhere in the explicitly declared inventory prevents a
        # complete ranking claim, even when admitted intervals separate.
        winner=possible[0]if len(possible)==1 and not refused else None
        status='partial_scope'if refused else 'separated_geometry'if winner else 'ambiguous_geometry'
        results.append(FacetRanking(status,rows,possible,winner,tuple(refused),elim,comparisons,refine_status))
    return FacetBatch(namespace,spec.labels,w,tuple(results),len(receipts),sum(r.frame.inspected for r in receipts.values()))
