"""G39 explicit partial-chart composition without filling unknown directions.

If B y = z+B o is the only known intermediate coordinate, next-map
z2 = y^T P is determined only along W with (I-B^T B) P W ≈ 0.
Return W^T Q target subspace and its overlap coordinates, never a full
filled intermediate point or a fact. Exact current support at every hop,
explicit caller path, no graph traversal or native grant.
"""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space import Atlas
from ..goa_orange.cross_space_ranked import RankedAtlasMap,project_ranked_current,prepare_ranked,project_ranked_many_current

@dataclass(frozen=True)
class PartialTransport:
    status:str
    anchor:str
    identity:str|None=None
    basis:tuple=()
    origin:tuple=()
    coordinates:tuple=()
    unknown_rank:int|None=None
    retained_ranks:tuple=()
    leakage:tuple=()
    pins:tuple=()
    roles:tuple=()
    map_digests:tuple=()
    conditional_error_bounds:tuple=()
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class TransportBatch:
    status:str
    points:tuple=()
    hkb_calls:int=0
    hkb_inspected:int=0
    execution_permitted:bool=field(default=False,init=False)

def step(basis,origin,coordinates,map_,*,max_leak=1e-10):
    B=np.asarray(basis,dtype=float);o=np.asarray(origin,dtype=float);z=np.asarray(coordinates,dtype=float)
    P,Q,t=map_.P,map_.Q,map_.origin
    if B.ndim!=2 or len(B)==0 or o.shape!=(B.shape[1],)or z.shape!=(len(B),)or B.shape[1]!=P.shape[0]or not all(np.isfinite(v).all()for v in (B,o,z))or not np.allclose(B@B.T,np.eye(len(B)),rtol=0,atol=2e-10)or not np.isfinite(max_leak)or not 0<=max_leak<=1e-7:
        raise ValueError('finite orthonormal intermediate overlap and explicit numerical tolerance')
    A=B@P;R=P-B.T@A
    _,sing,V=np.linalg.svd(R,full_matrices=False)
    keep=sing<=max_leak
    if not np.any(keep):return None
    W=V[keep].T
    target=W.T@Q
    out=(z+B@o)@(A@W)
    sign=np.where(target[np.arange(len(target)),np.argmax(abs(target),axis=1)]<0,-1.,1.)
    target=target*sign[:,None];out=out*sign
    leak=float(np.linalg.norm(R@W,ord=2))
    if leak>max_leak+2e-14 or not np.isfinite(out).all():return None
    return target,t,out,leak,float(np.linalg.norm(A@W,ord=2))

def transport_partial(body,atlas,maps,anchors,*,max_leak=1e-10,overlap_errors=None,intermediate_radii=None,share_current_reads=False):
    if type(atlas)is not Atlas or type(maps)is not tuple or not 1<=len(maps)<=8 or any(type(m)is not RankedAtlasMap for m in maps)or type(anchors)is not tuple or not 1<=len(anchors)<=128 or len(set(anchors))!=len(anchors):
        raise ValueError('explicit bounded directed chart path')
    if not np.isfinite(max_leak)or not 0<=max_leak<=1e-7:raise ValueError('explicit numerical tolerance')
    bounded=overlap_errors is not None or intermediate_radii is not None
    if bounded and (type(overlap_errors)is not tuple or type(intermediate_radii)is not tuple or len(overlap_errors)!=len(maps)or len(intermediate_radii)!=len(maps)-1 or any(not np.isfinite(v)or v<0 for v in (*overlap_errors,*intermediate_radii))):raise ValueError('explicit conditional per-map errors and complement radii')
    spec=lambda s:(s.key,s.scope,s.context,s.time,s.labels)
    if any(spec(u.target_support.spec)!=spec(v.source_support.spec)for u,v in zip(maps,maps[1:])):raise ValueError('noncomparable adjacent charts')
    if type(share_current_reads)is not bool:raise ValueError('explicit union read policy')
    if share_current_reads and len(maps)>1:
        # Later hops request only a FIT anchor already inside their support,
        # never an unknown intermediate candidate. One explicit same-atlas
        # union validation; no implication shared witnesses are independent.
        req=((maps[0],anchors),)+tuple((m,(m.fit_anchors[0],))for m in maps[1:])
        batch=project_ranked_many_current(body,atlas,req)
        p=batch.results[0];calls=batch.hkb_calls;inspected=batch.hkb_inspected
        later=batch.results[1:]
    else:
        p=project_ranked_current(body,atlas,maps[0],anchors);calls=p.hkb_calls;inspected=p.hkb_inspected;later=None
    if not p.points:return TransportBatch(p.status,hkb_calls=calls,hkb_inspected=inspected)
    rest=[];pp=set();rr=set()
    for i,m in enumerate(maps[1:]):
        if later is None:
            prep=prepare_ranked(body,atlas,m);calls+=prep.hkb_calls;inspected+=prep.hkb_inspected
            valid=prep.status=='prepared_numerical_only'
        else:
            result=later[i];valid=result.status=='candidate_only' and len(result.points)==1 and result.points[0].anchor==m.fit_anchors[0]
        if not valid:return TransportBatch('unqualified_path_support',hkb_calls=calls,hkb_inspected=inspected)
        # Exact source support was reconstructed immediately in this call.
        # These are map-support pins/roles, not evidence that the missing
        # intermediate candidate was observed.
        rest.append(m.map);pp.update(m.source_support.pins);pp.update(m.target_support.pins)
        rr.update(role for r in (m.source_support,m.target_support)for v in r.points for role in v.roles)
    out=[]
    for point in p.points:
        if point.status not in ('partial_overlap_candidate','full_overlap_candidate'):
            out.append(PartialTransport('unqualified_source_endpoint',point.anchor));continue
        B,o,z=point.target_basis,point.target_origin,point.overlap_coordinates;ranks=[len(B)];leaks=[];valid=True;bounds=[float(overlap_errors[0])]if bounded else []
        for i,m in enumerate(rest):
            value=step(B,o,z,m,max_leak=max_leak)
            if value is None:valid=False;break
            B,o,z,leak,gain=value;ranks.append(len(B));leaks.append(leak)
            if bounded:
                # Explicit hypotheses only; not guaranteed by FIT or CAL.
                bound=gain*bounds[-1]+leak*intermediate_radii[i]+overlap_errors[i+1]
                bounds.append(float(bound+2e-12*(1+bound+np.linalg.norm(z))))
        if not valid:
            out.append(PartialTransport('no_known_transport_direction',point.anchor,retained_ranks=tuple(ranks)));continue
        out.append(PartialTransport('conditional_transport_overlap',point.anchor,point.identity,tuple(tuple(map(float,row))for row in B),tuple(map(float,o)),tuple(map(float,z)),len(o)-len(B),tuple(ranks),tuple(leaks),tuple(sorted(pp|set(point.pins))),tuple(sorted(rr|set(point.typed_roles))),tuple(m.digest for m in maps),tuple(bounds)))
    return TransportBatch('conditional_only'if all(v.status=='conditional_transport_overlap'for v in out)else 'partially_admitted',tuple(out),calls,inspected)
