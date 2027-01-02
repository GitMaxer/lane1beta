"""Alternate typed current orientations; common support reads, independent math."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from .current_facet_scope import _CurrentFramePool,_CurrentFacetScope
from .current_contrastive_atlas import _preflight,_collect_orientation_support,_derive_orientation,ContrastiveAtlasFit,_rank_from_scopes
from .current_contrastive_set import CurrentSetProof,_derive
from .pooled_current_interval_set import _prepare_calibrated_union
from .batch_current_progressive_set import _validate_requests,_run_plans
from .multi_calibrated_progressive_context import CalibratedProgressiveContext,ContextProgressiveResult

@dataclass(frozen=True)
class MultiOrientationProgressiveBatch:
    status:str
    contexts:tuple
    source_calls:int
    source_bytes:int
    model_source_calls:int
    model_source_bytes:int
    models_derived:int
    derived_coefficient_bytes:int
    residual_rank_batches:int
    standalone_equivalent_source_calls:int
    standalone_equivalent_source_bytes:int
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def batch_multi_orientation_progressive_sets(body,*,contexts,max_reads=4096):
    if (type(body)is not KnowledgeBody or type(contexts)is not tuple or not 1<=len(contexts)<=8 or
        any(type(c)is not CalibratedProgressiveContext or type(c.key)is not str or not 1<=len(c.key)<=256 or type(c.proof)is not CurrentSetProof for c in contexts)or len({c.key for c in contexts})!=len(contexts)or type(max_reads)is not int or not 1<=max_reads<=4096):
        raise ValueError('bounded ordered explicit orientation contexts')
    r0=contexts[0].proof.orientation
    def support_key(r):return(r.namespace,r.specs,r.fit,r.select)
    if any(support_key(c.proof.orientation)!=support_key(r0)for c in contexts):raise ValueError('identical typed FIT/SEL source support required')
    pre=[];raw=[];declared=set();seen={}
    for c in contexts:
        r=c.proof.orientation;req,v=_validate_requests(body,c.proof,c.requests,max_reads);pre.append(req);raw.extend(v)
        paired,scopes,pks=_preflight(body,r.namespace,r.specs,r.fit,r.select,r.mode,r.regs,r.maxiter,max_reads)
        declared|=pks
    if (len(raw)>4096 or sum(len(c.requests)for c in contexts)>64 or
        sum(len(p.packet)for p in raw)+sum(len(q.packet)for p in (*r0.fit,*r0.select)for q in (p.left,p.right))+sum(len(pk)for s in r0.specs for pk in s.packets)>16<<20):
        raise ValueError('aggregate explicit orientation context cap')
    def preliminary(status):return MultiOrientationProgressiveBatch(status,(),0,0,0,0,0,0,0,0,0)
    for c in contexts:
        r=c.proof.orientation
        for q in c.requests:
            prepared=_prepare_calibrated_union(body,c.proof,q.query,q.candidates,q.query_group,max_reads)
            if prepared is None:return preliminary('union_scope_refused')
            _,queries,targets,packets=prepared;declared|=packets
            for spec,inv in zip(r.specs,(queries,targets),strict=True):
                z=_CurrentFacetScope(body,r.namespace,spec,(),inv,max_reads)
                if z.status!='ready':return preliminary(z.status)
                for ref,pk in z.packets.items():
                    expected=(ref.anchor,ref.identity)
                    if pk in seen and seen[pk]!=expected:raise ValueError('contradictory canonical orientation expectation')
                    seen[pk]=expected
    if len(declared)>max_reads:return preliminary('insufficient_read_budget')
    pool=_CurrentFramePool(body,r0.namespace,declared)
    try:
        scopes=tuple(_CurrentFacetScope(body,r0.namespace,s,(),tuple(getattr(p,k)for p in paired),max_reads,pool)for s,k in zip(r0.specs,('left','right')))
        status,support=_collect_orientation_support(paired,scopes,r0.fit)
        support_calls=pool.source_calls;support_bytes=pool.source_bytes
        if support is None:return MultiOrientationProgressiveBatch(status,(),support_calls,support_bytes,support_calls,support_bytes,0,0,0,0,0)
        fits={};residuals={};rows=[]
        for c,req in zip(contexts,pre,strict=True):
            r=c.proof.orientation;modelkey=(r.mode,r.regs,r.maxiter)
            if modelkey not in fits:
                now=_derive_orientation(r.namespace,r.specs,r.fit,r.select,r.mode,r.regs,r.maxiter,support);pool.guard()
                fits[modelkey]=ContrastiveAtlasFit('candidate_orientation_only',now,support_calls,support_bytes)
            fit=fits[modelkey]
            if fit.proof!=r:
                rows.append(ContextProgressiveResult(c.key,'stale_or_unqualified_model',c.proof.binding_sha,(),support_calls,support_bytes,0,0,False))
                continue
            before=(pool.source_calls,pool.source_bytes);rk=(r.binding_sha,req)
            fresh=rk not in residuals
            if fresh:
                queries=tuple(dict.fromkeys(z.query for z in req));targets=tuple(dict.fromkeys(p for z in req for p in z.candidates))
                rs=_CurrentFacetScope(body,r.namespace,r.specs[0],(),queries,max_reads,pool);rt=_CurrentFacetScope(body,r.namespace,r.specs[1],(),targets,max_reads,pool)
                pool.start_plan_trace()
                rankings=tuple(_rank_from_scopes(r,z.query,z.candidates,rs,rt,pool,fit)for z in req)
                deps=pool.finish_plan_trace();residuals[rk]=(rankings,deps)
            else:rankings,deps=residuals[rk]
            _,current=_derive(r,c.proof.residual,rankings,c.proof.calibration.mode,c.proof.calibration.risk)
            logical_deps=dict(deps)
            if current!=c.proof:
                status='stale_or_unqualified_residual';items=()
            else:
                status='complete';items=_run_plans(c.proof,c.requests,pool,fit,deps,max_reads)
                table={sha256(pk).hexdigest():pk for pk in pool.frames}
                if len(table)!=len(pool.frames):raise ValueError('canonical packet digest collision')
                for item in items:
                    for pksha,digest in item.residual_and_plan_dependencies:
                        pk=table[pksha]
                        if pool.frames[pk][1]!=digest:raise ValueError('current orientation source pin mismatch')
                        logical_deps[pk]=digest
            logical_bytes=sum(len(pk)+pool.frames[pk][2]for pk in logical_deps)
            rows.append(ContextProgressiveResult(c.key,status,c.proof.binding_sha,items,support_calls+len(logical_deps),
                support_bytes+logical_bytes,pool.source_calls-before[0],pool.source_bytes-before[1],fresh))
        pool.guard()
        summary_status='stale_or_unqualified_model'if all(z.status=='stale_or_unqualified_model'for z in rows)else'complete'
        return MultiOrientationProgressiveBatch(summary_status,tuple(rows),pool.source_calls,pool.source_bytes,support_calls,support_bytes,
            len(fits),sum(z.proof.model.model_bytes for z in fits.values()),len(residuals),sum(z.standalone_equivalent_source_calls for z in rows),sum(z.standalone_equivalent_source_bytes for z in rows))
    finally:pool.close()
