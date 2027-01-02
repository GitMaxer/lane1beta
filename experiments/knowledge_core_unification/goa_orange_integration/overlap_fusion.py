"""G26 complementary current overlap fusion from explicit independent maps.

For each projection Q_i (x-o_i)=z_i, concatenate constraints in one target
chart. SVD exposes supported row space, unknown complement, conditioning and
consistency residual. Assumptions of alignment accuracy remain conditional.
No missing dimension mean filling, HKB factual write, graph or execution.
"""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space_ranked import RankedAtlasMap,project_ranked_current

@dataclass(frozen=True)
class FusedOverlap:
    status:str
    anchor:str
    identity:str|None=None
    basis:tuple=()
    coordinates:tuple=()
    unknown_rank:int|None=None
    residual:float|None=None
    condition:float|None=None
    pins:tuple=()
    roles:tuple=()
    map_digests:tuple=()
    conditional_error_bound:float|None=None
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class FusionBatch:
    status:str
    points:tuple=()
    hkb_calls:int=0
    hkb_inspected:int=0
    execution_permitted:bool=field(default=False,init=False)

def fuse_overlap(body,atlas,maps,anchors,*,max_residual,max_condition,rank_tol=1e-8,rank_policy='refuse',overlap_errors=None):
    if type(maps)is not tuple or not 2<=len(maps)<=8 or any(type(m)is not RankedAtlasMap for m in maps)or len({m.digest for m in maps})!=len(maps)or type(anchors)is not tuple or not 1<=len(anchors)<=128 or len(set(anchors))!=len(anchors):
        raise ValueError('explicit distinct current maps and bounded anchors required')
    if not np.isfinite(max_residual)or max_residual<0 or not np.isfinite(max_condition)or max_condition<1 or not np.isfinite(rank_tol)or not 0<rank_tol<1:
        raise ValueError('explicit numerical bounds')
    if rank_policy not in ('refuse','truncate'):raise ValueError('explicit rank policy')
    if overlap_errors is not None and (type(overlap_errors)is not tuple or len(overlap_errors)!=len(maps)or any(not np.isfinite(e)or e<0 for e in overlap_errors)):raise ValueError('explicit per-map overlap error hypotheses')
    specs=[m.target_support.spec for m in maps];target=lambda s:(s.key,s.scope,s.context,s.time,s.labels)
    if any(target(s)!=target(specs[0])for s in specs):raise ValueError('one explicit target chart')
    # No claims of independent evidence from overlapping support witnesses.
    seen=set()
    for m in maps:
        groups={p[2]for r in (m.source_support,m.target_support)for p in r.pins}
        if seen&groups:return FusionBatch('shared_support_groups')
        seen|=groups
    projections=[project_ranked_current(body,atlas,m,anchors)for m in maps]
    calls=sum(r.hkb_calls for r in projections);inspected=sum(r.hkb_inspected for r in projections)
    if any(not r.points for r in projections):return FusionBatch('unqualified_support',hkb_calls=calls,hkb_inspected=inspected)
    tables=[{p.anchor:p for p in r.points}for r in projections];out=[]
    for k in anchors:
        if any(k not in t or t[k].status not in ('partial_overlap_candidate','full_overlap_candidate')for t in tables):
            out.append(FusedOverlap('unqualified_endpoint',k));continue
        vs=[t[k]for t in tables]
        if len({v.identity for v in vs})!=1:out.append(FusedOverlap('mismatched_identity',k));continue
        groups=set();dependent=False
        for v in vs:
            g={p[2]for p in v.pins}
            if g&groups:dependent=True
            groups|=g
        if dependent:out.append(FusedOverlap('shared_projection_groups',k));continue
        a=np.concatenate([np.asarray(v.target_basis)for v in vs],axis=0)
        b=np.concatenate([np.asarray(v.overlap_coordinates)+np.asarray(v.target_basis)@np.asarray(v.target_origin)for v in vs])
        u,s,w=np.linalg.svd(a,full_matrices=False)
        rank=int(np.sum(s>rank_tol*s[0]));cond=float(s[0]/s[rank-1])
        if cond>max_condition:
            if rank_policy=='refuse':out.append(FusedOverlap('ill_conditioned_overlap',k,condition=cond));continue
            rank=int(np.sum((s>rank_tol*s[0])&(s>=s[0]/max_condition)));cond=float(s[0]/s[rank-1])
        z=(u[:,:rank].T@b)/s[:rank];basis=w[:rank]
        # Canonical per-row sign, even when whole subspace orientation may
        # vary across independently recomputed SVDs with equal singular values.
        sign=np.where(basis[np.arange(rank),np.argmax(abs(basis),axis=1)]<0,-1.,1.)
        basis=basis*sign[:,None];z=z*sign
        residual=float(np.linalg.norm(a@(basis.T@z)-b))
        if residual>max_residual:out.append(FusedOverlap('inconsistent_overlap',k,residual=residual,condition=cond));continue
        out.append(FusedOverlap('conditional_fused_overlap',k,vs[0].identity,tuple(tuple(map(float,row))for row in basis),tuple(map(float,z)),a.shape[1]-rank,residual,cond,tuple(sorted({p for v in vs for p in v.pins})),tuple(sorted({p for v in vs for p in v.typed_roles})),tuple(v.map_digest for v in vs),None if overlap_errors is None else float(np.linalg.norm(overlap_errors)/s[rank-1]+2e-12)))
    return FusionBatch('conditional_only'if all(p.status=='conditional_fused_overlap'for p in out)else 'partially_admitted',tuple(out),calls,inspected)
