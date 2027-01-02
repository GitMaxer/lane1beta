"""Call-local source-current calibrated progressive batch, exact per-plan parity."""
from dataclasses import dataclass,field,replace
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_contrastive_set import CurrentSetProof,_derive,_requests
from .current_contrastive_atlas import _fit_proof,_rank_from_scopes
from .pooled_current_interval_set import _prepare_calibrated_union
from .current_progressive_interval_set import CurrentProgressiveIntervalSet,_progressive_from_scopes
from .observed_facet_bounds import FacetRequest

@dataclass(frozen=True)
class ProgressiveSetRequest:
    query:FacetRequest
    candidates:tuple
    query_group:int
    budget_bits:int
    policy:str='adaptive'
    round_width:int=8
    max_depth:int=16
    stop_when_converged:bool=True

@dataclass(frozen=True)
class ProgressiveSetBatchItem:
    """Result source counters are standalone-equivalent; acquisition deltas are actual."""
    result:CurrentProgressiveIntervalSet
    actual_new_source_calls:int
    actual_new_source_bytes:int
    residual_and_plan_dependencies:tuple
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ProgressiveSetBatch:
    status:str
    items:tuple
    source_calls:int
    source_bytes:int
    shared_source_calls:int
    shared_source_bytes:int
    standalone_equivalent_source_calls:int
    standalone_equivalent_source_bytes:int
    pool_accounted_source_serializations:int
    residual_and_plan_inspected:int
    execution_permitted:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)

def batch_progressive_current_interval_set(body,*,proof,requests,max_reads=4096):
    req,raw=_validate_requests(body,proof,requests,max_reads)
    r=proof.orientation
    def preliminary(status):return ProgressiveSetBatch(status,(),0,0,0,0,0,0,0,0)
    declared=set();seen={}
    for q in requests:
        prepared=_prepare_calibrated_union(body,proof,q.query,q.candidates,q.query_group,max_reads)
        if prepared is None:return preliminary('union_scope_refused')
        _,queries,targets,packets=prepared;declared|=packets
        for spec,inv in zip(r.specs,(queries,targets),strict=True):
            z=_CurrentFacetScope(body,r.namespace,spec,(),inv,max_reads)
            if z.status!='ready':return preliminary(z.status)
            for ref,pk in z.packets.items():
                expected=(ref.anchor,ref.identity)
                if pk in seen and seen[pk]!=expected:raise ValueError('contradictory canonical progressive batch expectation')
                seen[pk]=expected
    if len(declared)>max_reads:return preliminary('insufficient_read_budget')
    pool=_CurrentFramePool(body,r.namespace,declared)
    try:
        fit=_fit_proof(body,r,max_reads);pool.guard()
        def out(status,items=(),shared_calls=0,shared_bytes=0):
            return ProgressiveSetBatch(status,items,fit.source_calls+pool.source_calls,fit.source_bytes+pool.source_bytes,
                shared_calls,shared_bytes,sum(x.result.source_calls for x in items),sum(x.result.source_bytes for x in items),
                fit.source_calls+pool.serializations,pool.source_inspected)
        if fit.proof!=r:return out('stale_or_unqualified_residual',shared_calls=fit.source_calls,shared_bytes=fit.source_bytes)
        queries=tuple(dict.fromkeys(z.query for z in req));targets=tuple(dict.fromkeys(p for z in req for p in z.candidates))
        rs=_CurrentFacetScope(body,r.namespace,r.specs[0],(),queries,max_reads,pool);rt=_CurrentFacetScope(body,r.namespace,r.specs[1],(),targets,max_reads,pool)
        pool.start_plan_trace()
        rankings=tuple(_rank_from_scopes(r,z.query,z.candidates,rs,rt,pool,fit)for z in req)
        residual_deps=pool.finish_plan_trace()
        _,current=_derive(r,proof.residual,rankings,proof.calibration.mode,proof.calibration.risk)
        shared_calls=fit.source_calls+pool.source_calls;shared_bytes=fit.source_bytes+pool.source_bytes
        if current!=proof:return out('stale_or_unqualified_residual',shared_calls=shared_calls,shared_bytes=shared_bytes)
        items=_run_plans(proof,requests,pool,fit,residual_deps,max_reads)
        pool.guard();return out('complete',items,shared_calls,shared_bytes)
    finally:pool.close()


def _validate_requests(body,proof,requests,max_reads):
    if (type(body)is not KnowledgeBody or type(proof)is not CurrentSetProof or type(requests)is not tuple or
        not 1<=len(requests)<=64 or any(type(q)is not ProgressiveSetRequest for q in requests)or type(max_reads)is not int or not 1<=max_reads<=4096):
        raise ValueError('bounded explicit current progressive batch')
    r=proof.orientation;d=len(r.specs[1].labels)
    for q in requests:
        if (type(q.query)is not FacetRequest or type(q.candidates)is not tuple or not 1<=len(q.candidates)<=256 or
            any(type(v)is not FacetRequest or type(v.packet)is not bytes for v in (q.query,*q.candidates))or
            type(q.query_group)is not int or not 0<=q.query_group<2**31 or q.policy not in ('adaptive','fixed_uniform','fixed_query')or
            type(q.round_width)is not int or not 1<=q.round_width<=64 or type(q.max_depth)is not int or not 1<=q.max_depth<=16 or
            type(q.stop_when_converged)is not bool or type(q.budget_bits)is not int or not 0<=q.budget_bits<=len(q.candidates)*d*2*q.max_depth):
            raise ValueError('bounded explicit progressive batch plan')
    req=_requests(r,proof.residual)
    raw=tuple(p for z in req for p in (z.query,*z.candidates))+tuple(p for z in requests for p in (z.query,*z.candidates))
    if (len(raw)>4096 or len(req)+len(requests)>128 or
        sum(len(p.packet)for p in raw)+sum(len(q.packet)for p in (*r.fit,*r.select)for q in (p.left,p.right))+sum(len(pk)for s in r.specs for pk in s.packets)>16<<20):
        raise ValueError('aggregate explicit progressive batch cap')
    return req,raw


def _run_plans(proof,requests,pool,fit,residual_deps,max_reads):
    body=pool.body;r=proof.orientation
    items=[]
    for q in requests:
        ss=_CurrentFacetScope(body,r.namespace,r.specs[0],(),(q.query,),max_reads,pool)
        ts=_CurrentFacetScope(body,r.namespace,r.specs[1],(),q.candidates,max_reads,pool)
        before=(pool.source_calls,pool.source_bytes);pool.start_plan_trace()
        def item_out(status,query_source=None,rows=(),inventory=(),possible=(),certain=(),exact=False,psha=None,binding=None,logical=0,wire=0,trace=b'',evals=0,rounds=0):
            return CurrentProgressiveIntervalSet(status,query_source,rows,inventory,possible,certain,exact,psha,binding,0,0,logical,wire,trace,evals,rounds)
        result=_progressive_from_scopes(proof,q.query,q.candidates,q.query_group,q.budget_bits,q.policy,q.round_width,q.max_depth,q.stop_when_converged,ss,ts,pool,item_out)
        deps=dict((*residual_deps,*pool.finish_plan_trace()))
        logical_bytes=sum(len(pk)+pool.frames[pk][2]for pk in deps)
        result=replace(result,source_calls=fit.source_calls+len(deps),source_bytes=fit.source_bytes+logical_bytes)
        # Explicit digest identity rather than retaining source Frames after close.
        dep_pins=tuple(sorted((sha256(pk).hexdigest(),digest)for pk,digest in deps.items()))
        items.append(ProgressiveSetBatchItem(result,pool.source_calls-before[0],pool.source_bytes-before[1],dep_pins))
    return tuple(items)
