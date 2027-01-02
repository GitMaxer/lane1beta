"""Same current orientation, distinct explicit calibrated contexts and one source epoch."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_contrastive_set import CurrentSetProof,_derive
from .current_contrastive_atlas import _fit_proof,_rank_from_scopes
from .pooled_current_interval_set import _prepare_calibrated_union
from .batch_current_progressive_set import _validate_requests,_run_plans

@dataclass(frozen=True)
class CalibratedProgressiveContext:
    key:str
    proof:CurrentSetProof
    requests:tuple

@dataclass(frozen=True)
class ContextProgressiveResult:
    key:str
    status:str
    requested_calibration_sha:str
    items:tuple
    standalone_equivalent_source_calls:int
    standalone_equivalent_source_bytes:int
    actual_new_source_calls:int
    actual_new_source_bytes:int
    residual_ranks_recomputed:bool
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class MultiCalibratedProgressiveBatch:
    status:str
    contexts:tuple
    source_calls:int
    source_bytes:int
    model_source_calls:int
    model_source_bytes:int
    residual_rank_batches:int
    standalone_equivalent_source_calls:int
    standalone_equivalent_source_bytes:int
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def batch_contextual_progressive_sets(body,*,contexts,max_reads=4096):
    if (type(body)is not KnowledgeBody or type(contexts)is not tuple or not 1<=len(contexts)<=8 or
        any(type(c)is not CalibratedProgressiveContext or type(c.key)is not str or not 1<=len(c.key)<=256 or type(c.proof)is not CurrentSetProof for c in contexts)or len({c.key for c in contexts})!=len(contexts)or type(max_reads)is not int or not 1<=max_reads<=4096):
        raise ValueError('bounded ordered explicit calibrated contexts')
    r=contexts[0].proof.orientation
    if any(c.proof.orientation!=r for c in contexts):raise ValueError('identical current orientation required')
    pre=[];raw=[]
    for c in contexts:
        req,v=_validate_requests(body,c.proof,c.requests,max_reads);pre.append(req);raw.extend(v)
    if (len(raw)>4096 or sum(len(c.requests)for c in contexts)>64 or
        sum(len(p.packet)for p in raw)+sum(len(q.packet)for p in (*r.fit,*r.select)for q in (p.left,p.right))+sum(len(pk)for s in r.specs for pk in s.packets)>16<<20):
        raise ValueError('aggregate explicit calibrated context cap')
    def preliminary(status):return MultiCalibratedProgressiveBatch(status,(),0,0,0,0,0,0,0)
    declared=set();seen={}
    for c in contexts:
        for q in c.requests:
            prepared=_prepare_calibrated_union(body,c.proof,q.query,q.candidates,q.query_group,max_reads)
            if prepared is None:return preliminary('union_scope_refused')
            _,queries,targets,packets=prepared;declared|=packets
            for spec,inv in zip(r.specs,(queries,targets),strict=True):
                z=_CurrentFacetScope(body,r.namespace,spec,(),inv,max_reads)
                if z.status!='ready':return preliminary(z.status)
                for ref,pk in z.packets.items():
                    expected=(ref.anchor,ref.identity)
                    if pk in seen and seen[pk]!=expected:raise ValueError('contradictory canonical context expectation')
                    seen[pk]=expected
    if len(declared)>max_reads:return preliminary('insufficient_read_budget')
    pool=_CurrentFramePool(body,r.namespace,declared)
    try:
        fit=_fit_proof(body,r,max_reads);pool.guard()
        def out(status,rows=(),batches=0):
            return MultiCalibratedProgressiveBatch(status,rows,fit.source_calls+pool.source_calls,fit.source_bytes+pool.source_bytes,
                fit.source_calls,fit.source_bytes,batches,sum(z.standalone_equivalent_source_calls for z in rows),sum(z.standalone_equivalent_source_bytes for z in rows))
        if fit.proof!=r:return out('stale_or_unqualified_model')
        memo={};rows=[]
        for c,req in zip(contexts,pre,strict=True):
            before=(pool.source_calls,pool.source_bytes)
            fresh=req not in memo
            if fresh:
                queries=tuple(dict.fromkeys(z.query for z in req));targets=tuple(dict.fromkeys(p for z in req for p in z.candidates))
                rs=_CurrentFacetScope(body,r.namespace,r.specs[0],(),queries,max_reads,pool);rt=_CurrentFacetScope(body,r.namespace,r.specs[1],(),targets,max_reads,pool)
                pool.start_plan_trace()
                rankings=tuple(_rank_from_scopes(r,z.query,z.candidates,rs,rt,pool,fit)for z in req)
                deps=pool.finish_plan_trace();memo[req]=(rankings,deps)
            else:rankings,deps=memo[req]
            _,current=_derive(r,c.proof.residual,rankings,c.proof.calibration.mode,c.proof.calibration.risk)
            logical_deps=dict(deps)
            if current!=c.proof:
                status='stale_or_unqualified_residual';items=()
            else:
                status='complete';items=_run_plans(c.proof,c.requests,pool,fit,deps,max_reads)
                # Item deps are canonical packet SHA + Frame SHA. Resolve only
                # within actual pool inventory; no caller-supplied digest.
                table={sha256(pk).hexdigest():pk for pk in pool.frames}
                if len(table)!=len(pool.frames):raise ValueError('canonical packet digest collision')
                for item in items:
                    for pksha,digest in item.residual_and_plan_dependencies:
                        pk=table[pksha]
                        if pool.frames[pk][1]!=digest:raise ValueError('current context source pin mismatch')
                        logical_deps[pk]=digest
            logical_bytes=sum(len(pk)+pool.frames[pk][2]for pk in logical_deps)
            rows.append(ContextProgressiveResult(c.key,status,c.proof.binding_sha,items,fit.source_calls+len(logical_deps),
                fit.source_bytes+logical_bytes,pool.source_calls-before[0],pool.source_bytes-before[1],fresh))
        pool.guard();return out('complete',tuple(rows),len(memo))
    finally:pool.close()
