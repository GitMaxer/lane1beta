"""Explicit temporal path in local HKB chart, no graph traversal/completion.

Each caller-provided source region is read-only and time-stamped. Distinct
qualified stable overlap maps project the same observed entity to one reference
gauge. A missing/stale/foreign or unordered point refuses the whole signature;
there is no guessed intermediate sample or extrapolation. Numeric summaries
are geometric hypotheses, never observed HKB trajectory facts.
"""
from dataclasses import dataclass,field
from ..hkb.body import KnowledgeBody
from ..goa_orange.cross_space import Atlas,RigidMap,requalify,project_batch_current,extract,align
from .path_signature import PathSignature,summarize

@dataclass(frozen=True)
class TimedStep:
    region:str
    anchor:str
    transform:RigidMap|None=None

@dataclass(frozen=True)
class TrajectoryPoint:
    time:int
    context:str
    coordinate:tuple[float,...]
    pins:tuple
    roles:tuple
    map_digest:str|None

@dataclass(frozen=True)
class TrajectoryResult:
    status:str
    points:tuple[TrajectoryPoint,...]=()
    signature:PathSignature|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    refused_step:int|None=None
    execution_permitted:bool=field(default=False,init=False)


def trajectory(body,atlas,reference,steps,*,planes,batch_authority=False):
    if type(body)is not KnowledgeBody or type(atlas)is not Atlas:raise ValueError('typed current external HKB required')
    st=tuple(steps)
    if not 2<=len(st)<=32 or any(type(s)is not TimedStep for s in st):raise ValueError('bounded explicit time samples required')
    target=atlas.region(reference);times=[];regions=[];observed=[];expected_anchor=st[0].anchor;expected_role=None
    for n,s in enumerate(st):
        try:r=atlas.region(s.region);p=r.point(s.anchor)
        except KeyError:return TrajectoryResult('unobserved_trajectory_point',refused_step=n)
        if s.anchor!=expected_anchor or r.spec.scope!=target.spec.scope or r.width!=target.width:raise ValueError('same observed entity, scope and target width required')
        role={ (v[3],v[4],v[6])for v in p.roles }
        if len(role)!=1 or expected_role is not None and role!=expected_role:raise ValueError('incompatible trajectory typed roles')
        expected_role=role;times.append(r.spec.time);regions.append(r);observed.append(p)
        if s.region==reference:
            if s.transform is not None:raise ValueError('reference point has no transport')
        else:
            m=s.transform
            if type(m)is not RigidMap or (m.source,m.target)!=(s.region,reference)or s.anchor in m.fit_anchors+m.validation_anchors:raise ValueError('separate stable overlap map required')
    if any(b<=a for a,b in zip(times,times[1:])):raise ValueError('strictly ordered observed clock required')
    if type(batch_authority)is not bool:raise ValueError('explicit authority batching flag')
    if batch_authority:return _batched(body,atlas,target,st,regions,observed,times,planes)
    out=[];calls=inspected=0
    for n,(s,r,p)in enumerate(zip(st,regions,observed)):
        if s.transform is None:
            f=requalify(body,atlas,regions=(reference,));calls+=f.hkb_calls;inspected+=f.hkb_inspected
            if not f.current:return TrajectoryResult('stale_trajectory_point',hkb_calls=calls,hkb_inspected=inspected,refused_step=n)
            coords,pins,roles,digest=p.coordinate,p.pins,p.roles,None
        else:
            b=project_batch_current(body,atlas,s.transform,(s.anchor,));calls+=b.hkb_calls;inspected+=b.hkb_inspected
            if b.status!='candidate_only':return TrajectoryResult(b.status,hkb_calls=calls,hkb_inspected=inspected,refused_step=n)
            v=b.points[0];coords,pins,roles,digest=v.coordinate,v.pins,v.typed_roles,v.map_digest
        out.append(TrajectoryPoint(r.spec.time,r.spec.context,coords,pins,roles,digest))
    return TrajectoryResult('candidate_only',tuple(out),summarize([p.coordinate for p in out],times,planes),calls,inspected)


def _batched(body,atlas,target,st,regions,observed,times,planes):
    """One exact current union of all region reads; refit every map independently.

    This is not a cache across invocations. It avoids reading one reference
    region repeatedly, while retaining the same map generation and source
    checks as the standalone project_batch_current path.
    """
    if body._owner.namespace!=atlas.namespace:return TrajectoryResult('foreign_trajectory_owner',refused_step=0)
    used={r.spec.key:r for r in (target,*regions)}
    current=extract(body,tuple(used[k].spec for k in sorted(used)))
    calls,inspected=current.hkb_calls,current.hkb_inspected
    stale={k for k,r in used.items()if current.region(k).digest!=r.digest}
    if target.spec.key in stale:return TrajectoryResult('stale_trajectory_regions',hkb_calls=calls,hkb_inspected=inspected,refused_step=0)
    if stale:
        idx=next(i for i,s in enumerate(st)if s.region in stale)
        return TrajectoryResult('stale_trajectory_regions',hkb_calls=calls,hkb_inspected=inspected,refused_step=idx)
    out=[]
    for n,(s,r,p)in enumerate(zip(st,regions,observed)):
        if s.transform is None:coords,pins,roles,digest=p.coordinate,p.pins,p.roles,None
        else:
            m=s.transform
            if (r.digest,target.digest)!=(m.source_digest,m.target_digest):return TrajectoryResult('wrong_map_generation',hkb_calls=calls,hkb_inspected=inspected,refused_step=n)
            b=align(atlas,m.source,m.target,fit_anchors=m.fit_anchors,validation_anchors=m.validation_anchors,tolerance=m.tolerance,min_rank_ratio=m.rank_threshold)
            if b.candidate is None or b.candidate.digest!=m.digest:return TrajectoryResult('unqualified_transform',hkb_calls=calls,hkb_inspected=inspected,refused_step=n)
            deps=[rg.point(k)for k in m.fit_anchors+m.validation_anchors for rg in (r,target)]
            pins=tuple(sorted({q for d in deps for q in d.pins}|set(p.pins)))
            roles=tuple(sorted({q for d in deps for q in d.roles}|set(p.roles)))
            coords=m.apply(p.coordinate);digest=m.digest
        out.append(TrajectoryPoint(r.spec.time,r.spec.context,coords,pins,roles,digest))
    return TrajectoryResult('candidate_only',tuple(out),summarize([p.coordinate for p in out],times,planes),calls,inspected)
