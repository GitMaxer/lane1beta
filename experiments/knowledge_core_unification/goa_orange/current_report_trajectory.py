"""Explicit ordered direct-report displacement trajectories.

No graph discovery, relation inference, current source authentication or
factual composition. A path is an explicit ordered context inventory with
the same typed HKB role/identity/time/facet schema.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from time import perf_counter
from fractions import Fraction
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode
from .current_report_relation_atlas import _scope,_cost,read_report_endpoint,_capture_report_endpoint,CurrentReportRelation
from .current_report_availability import VALID
from .current_report_batch_serving import _CurrentInventory,_receipt
from .factorized_relation_atlas import _exp,_integer,_mean

@dataclass(frozen=True)
class ReportedTrajectory:
    status:str
    path:tuple=()
    common_groups:tuple=()
    common_source_pins:tuple=()
    endpoint_bindings:tuple=()
    endpoint_statuses:tuple=()
    source_status:tuple=()
    reported_disagreement:tuple=()
    same_group_steps:tuple=()
    displacement:tuple=()
    independent_edges:tuple=()
    naive_step_sum:tuple=() # sum of separately rounded independent hops
    independent_exact_sum:tuple=() # exact rational independent means before final rounding
    rounded_common_step_sum:tuple=()
    independent_exact_equal_to_common:bool|None=None
    direct_exact_equal_to_common:bool|None=None
    direct_endpoints:CurrentReportRelation|None=None
    explicit_request_sha:str|None=None
    decision_sha:str|None=None
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class TrajectoryBatch:
    status:str
    results:tuple=()
    hkb_calls:int=0
    event_checks:int=0
    raw_source_reads:int=0
    frame_bytes:int=0
    raw_source_bytes:int=0
    source_ms:float=0.
    preparation_ms:float=0.
    computation_ms:float=0.
    elapsed_ms:float=0.
    logical_numeric_bytes:int=0
    subset_cache_entries:int=0
    subset_cache_hits:int=0
    subset_cache_bytes:int=0
    receipt_cache_entries:int=0
    receipt_cache_hits:int=0
    receipt_cache_index_bytes:int=0
    request_cache_manifest_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def _paths(paths,requests):
    if (type(paths)is not tuple or not 1<=len(paths)<=256 or any(type(p)is not tuple or not 2<=len(p)<=16
        or any(type(c)is not str or c not in requests for c in p)or len(set(p))!=len(p)for p in paths)
        or len(set(paths))!=len(paths)or sum(map(len,paths))>2048):raise ValueError('explicit bounded distinct typed path inventory')
    return tuple(sorted({c for p in paths for c in p}))

def _request_manifest(c,requests):
    return dict(context=c,event=requests[c].event,target_identity=requests[c].target_identity,labels=requests[c].labels,query=Query.parse(requests[c].packet).wire().hex())

def _path_sha(path,requests,namespace,minimum,cache=None):
    rows=tuple(cache['requests'][c]for c in path)if cache is not None else tuple(_request_manifest(c,requests)for c in path)
    return sha256(encode(dict(version='goa.explicit-reported-trajectory-request.v1',namespace=namespace,minimum=minimum,ordered_endpoints=rows))).hexdigest()

def _step_sums(path,common,inv,mode,cache=None):
    """Integer sums over the *same* actual group IDs at every endpoint."""
    if mode=='direct':
        coords=tuple(inv.by[c][g]for c in path for g in common);d=inv.d
        exp=tuple(max(_exp(x[j])for x in coords)for j in range(d))
        accum=tuple(tuple(sum(_integer(inv.by[c][g][j],e)for g in common)for j,e in enumerate(exp))for c in path)
    else:
        exp=inv.exponents;ids=tuple(inv.gi[g]for g in common);mask=sum(1<<i for i in ids)
        def endpoint_sum(c):
            k=(c,mask)
            if cache is not None and k in cache['values']:
                cache['hits']+=1;return cache['values'][k]
            z=tuple(sum(inv.values[c][i][j]for i in ids)for j in range(inv.d))
            if cache is not None and len(cache['values'])<1024:
                cache['values'][k]=z;cache['bytes']+=len(c.encode())+max(1,(mask.bit_length()+7)//8)+sum(max(1,(abs(q).bit_length()+8)//8)for q in z)
            return z
        accum=tuple(endpoint_sum(c)for c in path)
    nums=tuple(tuple(y-x for x,y in zip(a,b,strict=True))for a,b in zip(accum[:-1],accum[1:],strict=True))
    total=tuple(sum(z[j]for z in nums)for j in range(inv.d))
    endpoints=tuple(b-a for a,b in zip(accum[0],accum[-1],strict=True))
    if total!=endpoints:raise ArithmeticError('exact same-group telescope mismatch')
    def rounded(z,a,b):
        return _mean(z,len(common),exp)if a<b else tuple(-v for v in _mean(tuple(-q for q in z),len(common),exp))
    return tuple(rounded(z,a,b)for z,a,b in zip(nums,path[:-1],path[1:],strict=True)),rounded(total,path[0],path[-1]),tuple(Fraction(q,len(common)<<e)for q,e in zip(total,exp,strict=True))

def _pair_exact(a,b,groups,inv,mode):
    if mode=='direct':
        return tuple(sum((Fraction(inv.by[b][g][j])-Fraction(inv.by[a][g][j])for g in groups),Fraction(0))/len(groups)for j in range(inv.d))
    ids=tuple(inv.gi[g]for g in groups)
    return tuple(Fraction(sum(inv.values[b][i][j]-inv.values[a][i][j]for i in ids),len(ids)<<e)for j,e in enumerate(inv.exponents))

def _trajectory(path,requests,reads,inv,means,exact_pairs,minimum,namespace,mode,cache):
    reqsha=_path_sha(path,requests,namespace,minimum,cache)
    def edge(a,b):
        if cache is None:return _receipt(a,b,reads,means,minimum)
        k=(a,b)
        if k in cache['receipts']:
            cache['receipt_hits']+=1;return cache['receipts'][k]
        x=_receipt(a,b,reads,means,minimum);cache['receipts'][k]=x;return x
    edges=tuple(edge(a,b)for a,b in zip(path[:-1],path[1:],strict=True))
    direct=edge(path[0],path[-1])
    naive=();exact_independent=None
    def exact(a,b):
        return exact_pairs[a,b]if a<b else tuple(-v for v in exact_pairs[b,a])
    if all(v.status=='reported_numeric_candidate_only'for v in edges):
        # Even the sum of *rounded* independently supported hop means uses
        # exact rational accumulation here; support mismatch not float error.
        naive=tuple(float(sum((Fraction(v.displacement[j])for v in edges),Fraction(0)))for j in range(inv.d))
        hops=tuple(exact(a,b)for a,b in zip(path[:-1],path[1:],strict=True))
        exact_independent=tuple(sum((v[j]for v in hops),Fraction(0))for j in range(inv.d))
    rr=tuple(reads[c]for c in path);failure=next((r.status for r in rr if r.status not in VALID),None)
    base=dict(path=path,endpoint_statuses=tuple((c,r.status,r.receipt.binding_sha if r.receipt else None)for c,r in zip(path,rr,strict=True)),independent_edges=edges,naive_step_sum=naive,independent_exact_sum=tuple(map(float,exact_independent))if exact_independent is not None else(),direct_endpoints=direct,explicit_request_sha=reqsha)
    if failure:return ReportedTrajectory('path_endpoint_refused',**base)
    bindings=tuple(r.receipt.binding_sha for r in rr);statuses=tuple(r.receipt.source_status for r in rr);disagree=tuple(r.receipt.reported_value_disagreement for r in rr)
    if mode=='direct':common=tuple(sorted(set.intersection(*(set(inv.by[c])for c in path))))
    else:
        mask=inv.masks.get(path[0],0)
        for c in path[1:]:mask&=inv.masks.get(c,0)
        common=tuple(g for i,g in enumerate(inv.groups)if mask>>i&1)
    pins=tuple((g,tuple((c,next(v.pins for v in reads[c].receipt.groups if v.group==g))for c in path))for g in common)
    base.update(common_groups=common,common_source_pins=pins,endpoint_bindings=bindings,source_status=statuses,reported_disagreement=disagree)
    if len(common)<minimum:return ReportedTrajectory('insufficient_common_actual_groups',**base)
    steps,delta,total=_step_sums(path,common,inv,mode,cache)
    rounded=tuple(float(sum((Fraction(v[j])for v in steps),Fraction(0)))for j in range(inv.d))
    independent_equal=exact_independent==total if exact_independent is not None else None
    direct_equal=exact(path[0],path[-1])==total if direct.status=='reported_numeric_candidate_only'else None
    payload=dict(version='goa.explicit-reported-trajectory.v1',request=reqsha,path=path,bindings=bindings,source_status=statuses,disagreement=disagree,common_groups=common,pins=pins,same_group_steps=steps,displacement=delta)
    return ReportedTrajectory('reported_common_group_trajectory_only',**base,same_group_steps=steps,displacement=delta,rounded_common_step_sum=rounded,independent_exact_equal_to_common=independent_equal,direct_exact_equal_to_common=direct_equal,decision_sha=sha256(encode(payload)).hexdigest())

_MAX_CAPTURE_FRAME_BYTES=4<<20

@dataclass(frozen=True)
class _CapturedTrajectoryBatch:
    batch:TrajectoryBatch
    endpoints:tuple


def current_report_trajectories(body,namespace,requests,paths,*,min_groups=2,mode='integer_cached'):
    """One exact fresh current report read per explicit endpoint in the path union.

    Independent edges/endpoints are diagnostics even when full trajectory
    refuses. No selection, search, inference or reuse of historical proof.
    """
    return _current_report_trajectories(body,namespace,requests,paths,min_groups=min_groups,mode=mode)


def _capture_current_report_trajectories(body,namespace,requests,paths,*,min_groups=2,mode='integer_cached'):
    """Explicit call-local immutable endpoint capture; not a reusable lease."""
    return _current_report_trajectories(body,namespace,requests,paths,min_groups=min_groups,mode=mode,_capture=True)


def _current_report_trajectories(body,namespace,requests,paths,*,min_groups=2,mode='integer_cached',_capture=False):
    """One exact fresh current report read per explicit endpoint in the path union.

    Independent edges/endpoints are diagnostics even when full trajectory
    refuses. No selection, search, inference or reuse of historical proof.
    """
    t=perf_counter();captured=()
    def finish(batch):return _CapturedTrajectoryBatch(batch,captured if batch.status=='reported_trajectory_batch_only' else ())if _capture else batch
    if type(body)is not KnowledgeBody or body._owner.namespace!=namespace:return finish(TrajectoryBatch('foreign_namespace'))
    if type(min_groups)is not int or not body._minimum<=min_groups<=64 or mode not in ('integer_cached','integer','direct'):return finish(TrajectoryBatch('invalid_trajectory_policy'))
    try:_scope(requests);by={v.context:v for v in requests};keys=_paths(paths,by)
    except (ValueError,TypeError):return finish(TrajectoryBatch('incompatible_trajectory_inventory'))
    owner=body._owner;journal=len(body._journal)
    if _capture:
        retained=[];captured_bytes=0
        for c in keys:
            r=_capture_report_endpoint(body,namespace,by[c],allow_unavailable=True)
            captured_bytes+=len(r.frame_wire)if r.frame_wire is not None else 0
            retained.append((c,r))
            if len(body._journal)!=journal or body._owner is not owner:
                return finish(TrajectoryBatch('group_or_owner_changed',**_cost(tuple(r.read for _,r in retained)),source_ms=(perf_counter()-t)*1000,elapsed_ms=(perf_counter()-t)*1000))
            if captured_bytes>_MAX_CAPTURE_FRAME_BYTES:
                return finish(TrajectoryBatch('captured_frame_storage_budget_refused',**_cost(tuple(r.read for _,r in retained)),source_ms=(perf_counter()-t)*1000,elapsed_ms=(perf_counter()-t)*1000))
        captured=tuple(retained);reads={c:r.read for c,r in captured}
    else:reads={c:read_report_endpoint(body,namespace,by[c],allow_unavailable=True)for c in keys}
    source=(perf_counter()-t)*1000
    t1=perf_counter();cost=_cost(tuple(reads.values()))
    if len({g for r in reads.values()for g,_,_ in r.values})>4096:return finish(TrajectoryBatch('actual_group_budget_refused',**cost,source_ms=source,elapsed_ms=(perf_counter()-t)*1000))
    inv=_CurrentInventory(reads,'integer'if mode=='integer_cached'else mode);cache={'values':{},'hits':0,'bytes':0,'receipts':{},'receipt_hits':0,'requests':{c:_request_manifest(c,by)for c in keys}}if mode=='integer_cached'else None
    control_pairs={tuple(sorted((a,b)))for p in paths for a,b in (*tuple(zip(p[:-1],p[1:],strict=True)),(p[0],p[-1]))}
    control=tuple(sorted((a,b)for a,b in control_pairs if a in inv.by and b in inv.by and inv.by[a]and inv.by[b]))
    prep=(perf_counter()-t1)*1000
    t2=perf_counter();means=inv.means(control,min_groups);exact_pairs={p:_pair_exact(*p,groups,inv,mode)for p,(groups,_)in means.items()if len(groups)>=min_groups};out=tuple(_trajectory(p,by,reads,inv,means,exact_pairs,min_groups,namespace,mode,cache)for p in paths);comp=(perf_counter()-t2)*1000
    if len(body._journal)!=journal or(_capture and body._owner is not owner):return finish(TrajectoryBatch('group_or_owner_changed',**cost,source_ms=source,preparation_ms=prep,computation_ms=comp,elapsed_ms=(perf_counter()-t)*1000,logical_numeric_bytes=inv.bytes,subset_cache_entries=len(cache['values'])if cache else 0,subset_cache_hits=cache['hits']if cache else 0,subset_cache_bytes=cache['bytes']if cache else 0,receipt_cache_entries=len(cache['receipts'])if cache else 0,receipt_cache_hits=cache['receipt_hits']if cache else 0,receipt_cache_index_bytes=sum(len(a.encode())+len(b.encode())+8 for a,b in cache['receipts'])if cache else 0,request_cache_manifest_bytes=sum(len(encode(v))for v in cache['requests'].values())if cache else 0))
    return finish(TrajectoryBatch('reported_trajectory_batch_only',out,**cost,source_ms=source,preparation_ms=prep,computation_ms=comp,elapsed_ms=(perf_counter()-t)*1000,logical_numeric_bytes=inv.bytes,subset_cache_entries=len(cache['values'])if cache else 0,subset_cache_hits=cache['hits']if cache else 0,subset_cache_bytes=cache['bytes']if cache else 0,receipt_cache_entries=len(cache['receipts'])if cache else 0,receipt_cache_hits=cache['receipt_hits']if cache else 0,receipt_cache_index_bytes=sum(len(a.encode())+len(b.encode())+8 for a,b in cache['receipts'])if cache else 0,request_cache_manifest_bytes=sum(len(encode(v))for v in cache['requests'].values())if cache else 0))
