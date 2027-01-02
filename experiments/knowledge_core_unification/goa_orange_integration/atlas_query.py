"""Readout-neutral join: actual HKB atlas -> qualified projected geometry.

The observed query anchor supplies the target coordinate. Selection never
rewrites HKB or maps detached HKB receipts onto native RoleAddress authority.
Optional metric and filter are advisory geometric operators, not source facts.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from ..goa_orange.cross_space import Atlas,RigidMap,project_batch_current
from ..goa_orange_geometry.geometry import ContextMetric
from ..goa_orange_geometry.learned_orientation import OrientedMetric
from ..goa_orange_geometry.reserved_orientation import ReservedOrientation
from .region import QueryRegion
from .localized_metric import LocalizedMetric

@dataclass(frozen=True)
class RankedCandidate:
    identity:str
    anchor:str
    coordinate:tuple[float,...]
    squared_distance:float
    pins:tuple
    roles:tuple
    metric_evidence:tuple[str,...]
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class AtlasQueryResult:
    status:str
    candidates:tuple[RankedCandidate,...]=()
    refusals:tuple[tuple[str,str],...]=()
    hkb_calls:int=0
    hkb_inspected:int=0
    map_digest:str|None=None
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class AtlasQueryBatch:
    results:tuple[AtlasQueryResult,...]
    hkb_calls:int
    hkb_inspected:int
    execution_permitted:bool=field(default=False,init=False)


def rank_atlas_batch(body,atlas,transform,anchors,query_anchors,*,metric=None,shares=None,region_filter=None,candidate_sets=None):
    """One actual HKB requalification for a bounded set of target queries.

    Metric `source_version` must be the current exact map digest. This binds
    chart generation, not independent authentication of caller's effect data.
    `region_filter` may reference only exact map/target digests; its selected
    inequalities remain geometric constraints, never logical facts.

    Optional per-query candidate_sets may differ while the explicit union is
    qualified exactly once; no search/inference of missing candidates occurs.
    The single temporary projection is never cached across calls. Caller
    must serialize the live HKB owner against writers. Counters live at the
    batch level; individual results do not repeat the same source reads.
    """
    if type(atlas) is not Atlas or type(transform) is not RigidMap:raise ValueError('typed atlas/map required')
    qs=tuple(query_anchors)
    if not qs or len(qs)>64 or len(set(qs))!=len(qs):raise ValueError('bounded unique target queries required')
    if type(anchors)is not tuple or not anchors or len(anchors)>4096 or len(set(anchors))!=len(anchors):raise ValueError('bounded unique candidate union required')
    if candidate_sets is not None:
        if type(candidate_sets)is not tuple or len(candidate_sets)!=len(qs) or any(type(a)is not tuple or not a or len(set(a))!=len(a) for a in candidate_sets):raise ValueError('one explicit nonempty candidate set per query')
        if set().union(*(set(a)for a in candidate_sets))!=set(anchors):raise ValueError('candidate sets must exactly cover explicit union')
    try:target=atlas.region(transform.target)
    except KeyError:
        return AtlasQueryBatch(tuple(AtlasQueryResult('unverified_query_anchor')for _ in qs),0,0)
    if metric is not None:
        # Explicit known numerical models only. This low-level operator still
        # does not authenticate effect evidence; use WitnessedMetricSession
        # for current HKB-backed outcomes.
        if type(metric) is ContextMetric:
            version,width,count,ids=metric.source_version,metric.chart.width,metric.anchor_count,metric.evidence_ids
        elif type(metric) is OrientedMetric:
            version,width,count,ids=metric.frame.source_version,metric.frame.basis.shape[0],len(metric.weights),metric.evidence_ids
        elif type(metric) is ReservedOrientation:
            version,width,count,ids=metric.frame.source_version,metric.frame.basis.shape[0],len(metric.base_weights),metric.seen_evidence_ids
        elif type(metric) is LocalizedMetric:
            version,width,count,ids=metric.source_version,metric.width,metric.anchor_count,()
        else:raise ValueError('known advisory metric required')
        if version!=transform.digest or width!=target.width or shares is None:
            raise ValueError('metric bound to current local map required')
        shares=np.asarray(shares,dtype=np.float64)
        if shares.ndim==1:shares=np.broadcast_to(shares,(len(qs),len(shares)))
        if shares.shape!=(len(qs),count):raise ValueError('one context simplex per target query')
    elif shares is not None:raise ValueError('context shares without metric')
    if region_filter is not None:
        if type(region_filter) is not QueryRegion or region_filter.positive.chart!=target.spec.key or region_filter.positive.dim!=target.width:
            raise ValueError('filter must match exact target chart')
        versions={'goa.map':transform.digest,'goa.target':target.digest}
        if any(versions.get(p.source)!=p.version for p in region_filter.pins):raise ValueError('foreign or stale filter pin')
    queries=[]
    for key in qs:
        try:queries.append(target.point(key))
        except KeyError:queries.append(None)
    if not any(q is not None for q in queries):
        return AtlasQueryBatch(tuple(AtlasQueryResult('unverified_query_anchor')for _ in qs),0,0)
    batch=project_batch_current(body,atlas,transform,anchors)
    if not batch.points:
        return AtlasQueryBatch(tuple(AtlasQueryResult(batch.status,map_digest=transform.digest)for _ in qs),batch.hkb_calls,batch.hkb_inspected)
    admitted=[p for p in batch.points if p.status=='candidate_only']
    refusals=[(p.anchor,p.status)for p in batch.points if p.status!='candidate_only']
    coords=np.asarray([p.coordinate for p in admitted],dtype=np.float64).reshape(-1,target.width)
    if len(admitted) and region_filter is not None:
        ok=region_filter.evaluate(coords,chart=target.spec.key,source_versions=versions)
        refusals.extend((p.anchor,'geometric_exclusion' if s==-1 else 'geometric_ambiguity')for p,s in zip(admitted,ok)if s!=1)
        admitted=[p for p,s in zip(admitted,ok)if s==1];coords=coords[ok==1]
    # Scope masks are local geometry only. Qualify the entire caller-supplied
    # union once, then retain the requested order/refusals for each query.
    admitted_by_anchor={p.anchor:(p,j)for j,p in enumerate(admitted)}
    refused_by_anchor=dict(refusals)
    results=[]
    for row,query in enumerate(queries):
        if query is None:
            results.append(AtlasQueryResult('unverified_query_anchor'));continue
        q=np.asarray(query.coordinate)
        if candidate_sets is None:
            local_admitted=admitted;local_coords=coords;local_refused=refusals
        else:
            scope=candidate_sets[row]
            local=[admitted_by_anchor[k]for k in scope if k in admitted_by_anchor]
            local_admitted=[p for p,j in local]
            local_coords=coords[[j for p,j in local]] if local else np.empty((0,target.width))
            # Preserve the same order as separate rank_atlas_batch: source
            # projection refusals first, then explicit filter refusals.
            local_refused=[(k,refused_by_anchor[k])for k in scope if k in refused_by_anchor and refused_by_anchor[k] not in ('geometric_exclusion','geometric_ambiguity')]
            local_refused.extend((k,refused_by_anchor[k])for k in scope if k in refused_by_anchor and refused_by_anchor[k] in ('geometric_exclusion','geometric_ambiguity'))
        if len(local_admitted):
            if metric is None:
                distances=np.sum((local_coords-q)**2,axis=-1); effect_ids=()
            else:
                distances=metric.squared_distance(local_coords,q,shares[row],source_version=transform.digest); effect_ids=metric.evidence_ids_for(shares[row]) if type(metric)is LocalizedMetric else ids
            if distances.shape!=(len(local_admitted),) or not np.isfinite(distances).all() or (distances<0).any():raise ValueError('invalid metric distance')
            out=tuple(sorted((RankedCandidate(p.identity,p.anchor,p.coordinate,float(d),tuple(sorted(set(p.pins)|set(query.pins))),tuple(sorted(set(p.typed_roles)|set(query.roles))),effect_ids)for p,d in zip(local_admitted,distances)),key=lambda v:(v.squared_distance,v.anchor)))
        else:out=()
        status='candidate_only' if out and not local_refused else 'partially_admitted' if out else 'no_admitted_candidates'
        results.append(AtlasQueryResult(status,out,tuple(local_refused),map_digest=transform.digest))
    return AtlasQueryBatch(tuple(results),batch.hkb_calls,batch.hkb_inspected)


def rank_atlas(body,atlas,transform,anchors,query_anchor,*,metric=None,shares=None,region_filter=None):
    batch=rank_atlas_batch(body,atlas,transform,anchors,(query_anchor,),metric=metric,shares=shares,region_filter=region_filter)
    return replace(batch.results[0],hkb_calls=batch.hkb_calls,hkb_inspected=batch.hkb_inspected)
