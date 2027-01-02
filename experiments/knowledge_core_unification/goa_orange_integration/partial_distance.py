"""Conditional geometric distance bounds for explicit unknown target complement.

Never mean-fill a partial point. For an orthonormal row basis Q and overlap
coefficient z, assume a hypothetical target x satisfies ||Q(x-o)-z|| <= eps
and ||x|| <= radius. The known-space and unknown orthogonal component bound
its squared distance to a current observed query. The simplex-coordinate
ball is a conservative superset of the product simplex. Epsilon is an
explicit hypothesis, never inferred as a guaranteed held-out error from CAL.
Consequently even a separated interval winner is conditional, not truth.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from ..goa_orange.cross_space import extract
from ..goa_orange.cross_space_ranked import RankedAtlasMap,PartialProjection,project_ranked_current

@dataclass(frozen=True)
class DistanceInterval:
    lower:float
    upper:float
    unknown_rank:int
    epsilon:float
    execution_permitted:bool=field(default=False,init=False)


def bounds(basis,origin,overlap,query,*,radius,epsilon):
    q=np.asarray(basis,dtype=np.float64);o=np.asarray(origin,dtype=np.float64);z=np.asarray(overlap,dtype=np.float64);x=np.asarray(query,dtype=np.float64)
    if q.ndim!=2 or len(q)==0 or o.shape!=(q.shape[1],)or x.shape!=o.shape or z.shape!=(len(q),)or not all(np.isfinite(a).all()for a in (q,o,z,x))or not np.allclose(q@q.T,np.eye(len(q)),rtol=0,atol=2e-10):raise ValueError('finite orthonormal overlap required')
    if not np.isfinite(radius)or radius<=0 or not np.isfinite(epsilon)or epsilon<0:raise ValueError('explicit finite domain and error hypothesis required')
    if np.linalg.norm(x)>radius+1e-12:raise ValueError('query outside declared target radius')
    u=q@o+z;v=q@x;umin=max(0.,float(np.linalg.norm(u))-epsilon)
    if umin>radius+1e-12:raise ValueError('overlap incompatible with radius hypothesis')
    d=float(np.linalg.norm(u-v));unknown=q.shape[1]-q.shape[0]
    if unknown<0:raise ValueError('invalid overlap rank')
    if unknown:
        max_perp=np.sqrt(max(0.,radius*radius-umin*umin));query_perp=float(np.linalg.norm(x-q.T@v))
    else:max_perp=query_perp=0.
    low=max(0.,d-epsilon)**2+max(0.,query_perp-max_perp)**2
    high=(d+epsilon)**2+(query_perp+max_perp)**2
    # Outward rounding margin for float64, not a formal machine proof.
    margin=2e-12*max(1.,high)
    return DistanceInterval(float(max(0.,low-margin)),float(high+margin),int(unknown),float(epsilon))

@dataclass(frozen=True)
class PartialCandidate:
    anchor:str
    identity:str
    bounds:DistanceInterval
    pins:tuple
    roles:tuple
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class PartialRanking:
    status:str
    candidates:tuple[PartialCandidate,...]=()
    possible_winners:tuple[str,...]=()
    conditional_winner:str|None=None
    refusals:tuple[tuple[str,str],...]=()
    hkb_calls:int=0
    hkb_inspected:int=0
    execution_permitted:bool=field(default=False,init=False)


def rank_partial_conditional(body,atlas,map_,anchors,query_anchor,*,epsilon,method="ball"):
    if type(map_)is not RankedAtlasMap or not np.isfinite(epsilon)or epsilon<0 or method not in ('ball','simplex'):raise ValueError('typed partial map and explicit nonnegative epsilon required')
    if body._owner.namespace!=atlas.namespace:return PartialRanking('foreign_atlas_namespace')
    target=atlas.region(map_.target_support.spec.key)
    try:q=target.point(query_anchor)
    except KeyError:return PartialRanking('unverified_query_anchor')
    # Only current named target query; never retrieve full target value of
    # other candidates (unknown complement stays unknown).
    fresh=extract(body,(replace(target.spec,packets=tuple(r.packet for r in q.evidence)),))
    try:now=fresh.regions[0].point(query_anchor)
    except KeyError:return PartialRanking('stale_query_anchor',hkb_calls=fresh.hkb_calls,hkb_inspected=fresh.hkb_inspected)
    if now!=q:return PartialRanking('stale_query_anchor',hkb_calls=fresh.hkb_calls,hkb_inspected=fresh.hkb_inspected)
    b=project_ranked_current(body,atlas,map_,anchors);calls=fresh.hkb_calls+b.hkb_calls;inspected=fresh.hkb_inspected+b.hkb_inspected
    if not b.points:return PartialRanking(b.status,hkb_calls=calls,hkb_inspected=inspected)
    radius=float(np.sqrt(2*len(target.spec.labels)/3.));out=[];ref=[]
    for p in b.points:
        if p.status not in ('partial_overlap_candidate','full_overlap_candidate'):ref.append((p.anchor,p.status));continue
        try:
            if method=='simplex':
                from .simplex_bounds import simplex_distance
                d=simplex_distance(p.target_basis,p.target_origin,p.overlap_coordinates,q.coordinate,epsilon=epsilon).distance
            else:d=bounds(p.target_basis,p.target_origin,p.overlap_coordinates,q.coordinate,radius=radius,epsilon=epsilon)
        except ValueError:ref.append((p.anchor,'incompatible_overlap_hypothesis'));continue
        out.append(PartialCandidate(p.anchor,p.identity,d,tuple(sorted(set(p.pins)|set(q.pins))),tuple(sorted(set(p.typed_roles)|set(q.roles)))))
    out=tuple(sorted(out,key=lambda p:(p.bounds.lower,p.anchor)))
    if not out:return PartialRanking('no_conditional_candidates',refusals=tuple(ref),hkb_calls=calls,hkb_inspected=inspected)
    best=min(p.bounds.upper for p in out);possible=tuple(p.anchor for p in out if p.bounds.lower<=best)
    winner=possible[0]if len(possible)==1 and not ref else None
    status='partial_scope'if ref else 'conditional_separated'if winner else 'conditional_ambiguous'
    return PartialRanking(status,out,possible,winner,tuple(ref),calls,inspected)
