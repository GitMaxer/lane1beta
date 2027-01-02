"""G24 source-current ordered relation displacement in explicit partial overlap.
No graph search, full target point, inferred relation fact or execution grant.
"""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space_ranked import project_ranked_current

@dataclass(frozen=True)
class OverlapEdge:
    left:str
    right:str
    delta:tuple[float,...]
    pins:tuple
    roles:tuple

@dataclass(frozen=True)
class OverlapPath:
    status:str
    anchors:tuple
    edges:tuple=()
    displacement:tuple=()
    overlap_length:float|None=None
    unknown_target_rank:int|None=None
    map_digest:str|None=None
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class RelationBatch:
    status:str
    paths:tuple=()
    hkb_calls:int=0
    hkb_inspected:int=0
    execution_permitted:bool=field(default=False,init=False)

def relation_paths(body,atlas,map_,paths):
    """Caller-supplied directed paths only, one exact source qualification."""
    if type(paths)is not tuple or not 1<=len(paths)<=64 or any(type(p)is not tuple or not 2<=len(p)<=64 or any(type(k)is not str or not k for k in p)or any(a==b for a,b in zip(p,p[1:]))for p in paths):
        raise ValueError('bounded explicit directed paths required')
    anchors=tuple(sorted({k for p in paths for k in p}))
    if len(anchors)>128 or len(set(paths))!=len(paths):raise ValueError('unique bounded path inventory')
    q=project_ranked_current(body,atlas,map_,anchors)
    if not q.points:return RelationBatch(q.status,hkb_calls=q.hkb_calls,hkb_inspected=q.hkb_inspected)
    found={v.anchor:v for v in q.points};results=[]
    for p in paths:
        if any(k not in found or found[k].status not in ('partial_overlap_candidate','full_overlap_candidate')for k in p):
            results.append(OverlapPath('unqualified_path_endpoint',p));continue
        vs=tuple(found[k]for k in p)
        if any((v.map_digest,v.support_digest,v.target_basis,v.target_origin,v.unknown_target_rank)!=(vs[0].map_digest,vs[0].support_digest,vs[0].target_basis,vs[0].target_origin,vs[0].unknown_target_rank)for v in vs):
            results.append(OverlapPath('noncomparable_overlap',p));continue
        edges=[];length=0.
        for a,b in zip(vs,vs[1:]):
            d=np.asarray(b.overlap_coordinates)-np.asarray(a.overlap_coordinates)
            edges.append(OverlapEdge(a.anchor,b.anchor,tuple(map(float,d)),tuple(sorted(set(a.pins)|set(b.pins))),tuple(sorted(set(a.typed_roles)|set(b.typed_roles)))))
            length+=float(np.linalg.norm(d))
        # Endpoint direct avoids unnecessary cancellation error. Ordered
        # edge path retains all intermediate sources and direction; one
        # closed path zero displacement does not certify target closure.
        net=np.asarray(vs[-1].overlap_coordinates)-np.asarray(vs[0].overlap_coordinates)
        results.append(OverlapPath('candidate_only',p,tuple(edges),tuple(map(float,net)),length,vs[0].unknown_target_rank,vs[0].map_digest))
    return RelationBatch('candidate_only'if all(r.status=='candidate_only'for r in results)else 'partially_admitted',tuple(results),q.hkb_calls,q.hkb_inspected)
