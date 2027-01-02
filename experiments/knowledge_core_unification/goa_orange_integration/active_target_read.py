"""G19 bounded target read acquisition, not graph traversal or fact inference.

Projection guides order only; an unread complement is never assigned a score.
Complete ranking is declared only when every supplied explicit target packet
has returned an observed matching anchor, identity, scope, role and time.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from ..hkb.contract import Query
from ..goa_orange.cross_space import extract
from ..goa_orange.cross_space_ranked import project_ranked_current

@dataclass(frozen=True)
class TargetRead:
    anchor:str
    identity:str
    distance:float
    pins:tuple
    roles:tuple
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class Acquisition:
    status:str
    ranked:tuple=()
    unread:tuple=()
    refused:tuple=()
    order:tuple=()
    hkb_calls:int=0
    hkb_inspected:int=0
    target_calls:int=0
    execution_permitted:bool=field(default=False,init=False)

def acquire(body,atlas,map_,query_anchor,requests,*,budget,policy='overlap',seed=0):
    """Requests are explicit (anchor, packet) pairs from caller, never discovered.

    Budgets count target acquisition calls; all query and projection authority
    calls are separately charged in total. Fixed/random baselines need no map
    qualification because they do not consume inferred coordinates.
    """
    if type(requests)is not tuple or not 0<len(requests)<=4096 or type(budget)is not int or not 1<=budget<=len(requests) or policy not in ('overlap','fixed','random'):
        raise ValueError('bounded request and acquisition policy required')
    if body._owner.namespace!=atlas.namespace:return Acquisition('foreign_atlas_namespace')
    source=atlas.region(map_.source_support.spec.key);target=atlas.region(map_.target_support.spec.key)
    if any(type(p)is not bytes for _,p in requests) or sum(len(p) for _,p in requests)>16<<20:
        raise ValueError('bounded packet volume required')
    pairs=dict(requests)
    if len(pairs)!=len(requests) or len(set(pairs.values()))!=len(pairs):
        raise ValueError('unique anchors and explicit packets required')
    # Preflight all caller-supplied paths before reads; require same orientation
    # relation/role as the observed query and exact target context.
    q=target.point(query_anchor)
    reference=Query.parse(q.evidence[0].packet)
    if len(q.evidence)!=1:raise ValueError('single explicit target query required')
    ro=reference.orientations[0]
    for k,p in requests:
        if type(k)is not str or type(p)is not bytes:raise ValueError('typed request')
        source.point(k)
        qp=Query.parse(p)
        if (qp.scope,qp.context,qp.time)!=(target.spec.scope,target.spec.context,target.spec.time) or len(qp.orientations)!=1:
            raise ValueError('wrong target context')
        o=qp.orientations[0]
        if (o.predicate,o.from_role,o.to_role)!=(ro.predicate,ro.from_role,ro.to_role):
            raise ValueError('wrong target roles')
    qc=extract(body,(replace(target.spec,packets=(q.evidence[0].packet,)),))
    calls=qc.hkb_calls;inspected=qc.hkb_inspected
    try:now=qc.regions[0].point(query_anchor)
    except KeyError:return Acquisition('stale_query',hkb_calls=calls,hkb_inspected=inspected)
    if now!=q:return Acquisition('stale_query',hkb_calls=calls,hkb_inspected=inspected)
    x=np.asarray(q.coordinate)
    keys=tuple(sorted(pairs))
    if policy=='random':
        order=tuple(np.random.default_rng(seed).permutation(keys).tolist())
    elif policy=='fixed':order=keys
    else:
        p=project_ranked_current(body,atlas,map_,keys);calls+=p.hkb_calls;inspected+=p.hkb_inspected
        if p.status!='candidate_only' or len(p.points)!=len(keys) or any(t.status not in ('partial_overlap_candidate','full_overlap_candidate') for t in p.points):
            return Acquisition('uncurrent_projection',unread=keys,hkb_calls=calls,hkb_inspected=inspected)
        order=tuple(t.anchor for t in sorted(p.points,key=lambda t:(float(np.linalg.norm(np.asarray(t.overlap_coordinates)-np.asarray(t.target_basis)@(x-np.asarray(t.target_origin)))),t.anchor)))
    used=order[:budget];unread=order[budget:]
    target_calls=0;out=[];ref=[]
    for k in used:
        audit=extract(body,(replace(target.spec,packets=(pairs[k],)),))
        target_calls+=audit.hkb_calls;calls+=audit.hkb_calls;inspected+=audit.hkb_inspected
        try:point=audit.regions[0].point(k)
        except KeyError:
            ref.append((k,'unobserved_or_wrong_anchor'));continue
        if point.identity!=source.point(k).identity:
            ref.append((k,'wrong_identity'));continue
        out.append(TargetRead(k,point.identity,float(np.sum((np.asarray(point.coordinate)-x)**2)),tuple(sorted(set(point.pins)|set(q.pins))),tuple(sorted(set(point.roles)|set(q.roles)))))
    return Acquisition('complete_observed_ranking' if not unread and not ref else 'observed_subset_only',tuple(sorted(out,key=lambda a:(a.distance,a.anchor))),unread,tuple(ref),used,calls,inspected,target_calls)

@dataclass(frozen=True)
class AcquisitionBatch:
    results:tuple
    hkb_calls:int
    hkb_inspected:int
    target_calls:int
    execution_permitted:bool=field(default=False,init=False)

def acquire_direct_batch(body,atlas,map_,query_anchors,requests):
    """Strong complete direct comparator: one source-current read of each
    explicit packet in this single call. No persistent HKB result cache.
    Every result retains only its exact query and candidate evidence.
    """
    from ..goa_orange.cross_space import _region
    if type(query_anchors)is not tuple or not 1<=len(query_anchors)<=64 or len(set(query_anchors))!=len(query_anchors):
        raise ValueError('bounded unique target query anchors required')
    if body._owner.namespace!=atlas.namespace:return AcquisitionBatch(tuple(Acquisition('foreign_atlas_namespace')for _ in query_anchors),0,0,0)
    source=atlas.region(map_.source_support.spec.key);target=atlas.region(map_.target_support.spec.key)
    if type(requests)is not tuple or not 1<=len(requests)<=4096:
        raise ValueError('bounded targets required')
    pairs=dict(requests)
    if len(pairs)!=len(requests) or any(type(p)is not bytes for p in pairs.values()) or len(set(pairs.values()))!=len(pairs):
        raise ValueError('unique typed packets required')
    queries=tuple(target.point(k)for k in query_anchors)
    if any(len(q.evidence)!=1 for q in queries):raise ValueError('single explicit target query required')
    paths=tuple(q.evidence[0].packet for q in queries);keys=tuple(sorted(pairs))
    all_packets=tuple(dict.fromkeys((*paths,*(pairs[k]for k in keys))))
    if len(all_packets)>4096 or sum(len(p)for p in all_packets)>16<<20:raise ValueError('request volume')
    role=None
    for p in all_packets:
        qp=Query.parse(p)
        if (qp.scope,qp.context,qp.time)!=(target.spec.scope,target.spec.context,target.spec.time) or len(qp.orientations)!=1:raise ValueError('wrong target context')
        o=qp.orientations[0];r=(o.predicate,o.from_role,o.to_role)
        if role is not None and r!=role:raise ValueError('wrong target roles')
        role=r
    for k in keys:source.point(k)
    a=extract(body,(replace(target.spec,packets=all_packets),))
    reads={r.packet:r for r in a.regions[0].receipts}
    # Reconstitute each exact packet independently; do not let an observation
    # of a different directional role resolve a missing or conflicting query.
    def point(p,k):
        canonical=Query.parse(p).wire()
        r=reads[canonical]
        g=_region(replace(target.spec,packets=(canonical,)),(r,))
        try:return g.point(k)
        except KeyError:return None
    observed={k:point(pairs[k],k)for k in keys}
    ref=tuple((k,'unobserved_or_wrong_anchor' if observed[k] is None else 'wrong_identity')for k in keys if observed[k] is None or observed[k].identity!=source.point(k).identity)
    valid={k:p for k,p in observed.items() if k not in dict(ref)}
    results=[]
    for q,p in zip(queries,paths,strict=True):
        now=point(p,q.anchor)
        if now!=q:results.append(Acquisition('stale_query',unread=keys));continue
        x=np.asarray(q.coordinate)
        rows=tuple(sorted((TargetRead(k,v.identity,float(np.sum((np.asarray(v.coordinate)-x)**2)),tuple(sorted(set(v.pins)|set(q.pins))),tuple(sorted(set(v.roles)|set(q.roles))))for k,v in valid.items()),key=lambda t:(t.distance,t.anchor)))
        results.append(Acquisition('observed_subset_only'if ref else 'complete_observed_ranking',rows,(),ref,keys))
    # Aggregate counts only; per-query values don't pretend shared reads are free.
    return AcquisitionBatch(tuple(results),a.hkb_calls,a.hkb_inspected,len(set(Query.parse(p).wire()for p in pairs.values())))
