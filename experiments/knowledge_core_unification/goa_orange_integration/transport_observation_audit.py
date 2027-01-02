"""G41 direct current target observation reconciles a conditional path.

The caller supplies explicit target query packets, no search. Requalify
path in the same call, then read actual target only when requested. Direct
observed geometry remains separate from conditional source predictions:
stale path never invalidates independently current target observation.
No fact write, automatic repair, or execution authority.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from ..hkb.contract import Query
from ..goa_orange.cross_space import extract
from ..goa_orange.cross_space_ranked import RankedAtlasMap
from .partial_transport_path import transport_partial

@dataclass(frozen=True)
class TargetAudit:
    anchor:str
    status:str
    observed:object|None=None
    conditional:object|None=None
    overlap_error:float|None=None
    declared_bound:float|None=None
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class TargetAuditBatch:
    rows:tuple
    path_status:str
    hkb_calls:int
    hkb_inspected:int
    target_calls:int
    execution_permitted:bool=field(default=False,init=False)

def audit_transport_target(body,atlas,maps,requests,*,max_leak=1e-10,overlap_errors=None,intermediate_radii=None):
    if type(maps)is not tuple or not 1<=len(maps)<=8 or any(type(m)is not RankedAtlasMap for m in maps)or type(requests)is not tuple or not 1<=len(requests)<=128:
        raise ValueError('explicit bounded source path and target requests')
    pairs=dict(requests)
    if len(pairs)!=len(requests)or any(type(k)is not str or not k or type(p)is not bytes for k,p in requests)or len(set(pairs.values()))!=len(pairs)or sum(len(p)for p in pairs.values())>16<<20:raise ValueError('unique bounded typed target packets')
    if body._owner.namespace!=atlas.namespace:return TargetAuditBatch(tuple(TargetAudit(k,'foreign_atlas_namespace')for k in pairs),'foreign_atlas_namespace',0,0,0)
    target=atlas.region(maps[-1].target_support.spec.key);source=atlas.region(maps[0].source_support.spec.key)
    # Exact target scope/time/roles, same as map's observed target support.
    q0=Query.parse(maps[-1].target_support.spec.packets[0]);o0=q0.orientations[0]
    for k,p in requests:
        source.point(k)
        q=Query.parse(p)
        if (q.scope,q.context,q.time)!=(target.spec.scope,target.spec.context,target.spec.time)or len(q.orientations)!=1:raise ValueError('wrong explicit target context')
        o=q.orientations[0]
        if (o.predicate,o.from_role,o.to_role)!=(o0.predicate,o0.from_role,o0.to_role):raise ValueError('wrong target role')
    # No held target observations enter the path computation.
    path=transport_partial(body,atlas,maps,tuple(pairs),max_leak=max_leak,overlap_errors=overlap_errors,intermediate_radii=intermediate_radii)
    current=extract(body,(replace(target.spec,packets=tuple(pairs.values())),))
    # Resolve each explicitly addressed packet independently to avoid blending
    # geometries or allowing a different packet to mask the wrong identity.
    from ..goa_orange.cross_space import _region
    receipts={r.packet:r for r in current.regions[0].receipts};pred={p.anchor:p for p in path.points};rows=[]
    for k,p in requests:
        canonical=Query.parse(p).wire();reg=_region(replace(target.spec,packets=(canonical,)),(receipts[canonical],))
        guess=pred.get(k)
        try:point=reg.point(k)
        except KeyError:
            rows.append(TargetAudit(k,'target_unobserved_or_wrong_anchor',conditional=guess));continue
        if point.identity!=source.point(k).identity:
            rows.append(TargetAudit(k,'wrong_target_identity',conditional=guess));continue
        if guess is None or guess.status!='conditional_transport_overlap':
            rows.append(TargetAudit(k,'observed_without_current_transport',point,guess));continue
        actual=np.asarray(guess.basis)@(np.asarray(point.coordinate)-np.asarray(guess.origin))
        err=float(np.linalg.norm(np.asarray(guess.coordinates)-actual))
        bound=guess.conditional_error_bounds[-1]if guess.conditional_error_bounds else None
        status='observed_compared'if bound is None else 'observed_within_declared_bound'if err<=bound else 'observed_disagrees_with_declared_bound'
        rows.append(TargetAudit(k,status,point,guess,err,bound))
    return TargetAuditBatch(tuple(rows),path.status,path.hkb_calls+current.hkb_calls,path.hkb_inspected+current.hkb_inspected,current.hkb_calls)
