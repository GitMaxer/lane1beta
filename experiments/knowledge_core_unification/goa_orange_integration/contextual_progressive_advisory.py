"""Explicit current G131/G132/G134 external diagnostic, not native input or authority.

The nested G123 receipt counters are standalone-equivalent, never attributed
as repeated actual HKB reads. The outer batch records the measured acquisition.
Caller serializes the live HKB owner. No captured source reuse across calls.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from .batch_current_progressive_set import batch_progressive_current_interval_set
from .current_contrastive_set import CurrentSetProof
from .multi_orientation_progressive_context import batch_multi_orientation_progressive_sets
from .multi_calibrated_progressive_context import CalibratedProgressiveContext,batch_contextual_progressive_sets
from .calibrated_interval_advisory import _base_policy,_produce,_produce_document
from .contrastive_geometry_advisory import _declared

VERSION='goa.contextual-progressive-advisory.v1'
_MAX_WIRE=8<<20

@dataclass(frozen=True)
class ContextualProgressiveAdvisory:
    status:str
    wire:bytes
    external_geometry_only:bool=field(default=True,init=False)
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _plan_policy(proof,q,max_reads):
    return dict(_base_policy(proof,max_reads),engine='round',source_engine='pooled',
        budget_bits=q.budget_bits,policy=q.policy,round_width=q.round_width,
        max_depth=q.max_depth,stop_when_converged=q.stop_when_converged)

def _declared_plan(c,q,max_reads,*,_memo=None):
    m=c.proof.orientation
    declared,refs=_declared(m,c.proof.residual,q.query,q.candidates,_memo=_memo)
    return dict(query_group=q.query_group,policy=_plan_policy(c.proof,q,max_reads),
        declared_queries=declared,declared_plan_refs=refs,
        raw_packet_shas=tuple(sha256(p.packet).hexdigest()for p in (q.query,*q.candidates)),
        requested_candidate_order=tuple(p.anchor for p in q.candidates))

def _actual_contextual_batch(body,*,contexts,engine,max_reads):
    if (type(body)is not KnowledgeBody or type(contexts)is not tuple or
        not 1<=len(contexts)<=8 or any(type(c)is not CalibratedProgressiveContext or type(c.key)is not str or not 1<=len(c.key)<=256 or type(c.proof)is not CurrentSetProof for c in contexts)or
        len({c.key for c in contexts})!=len(contexts)or
        type(engine)is not str or engine not in ('single','multi','multi_orientation')or
        (engine=='single'and len(contexts)!=1)):
        raise ValueError('explicit bounded contextual progressive advisory')
    owner=body._owner;epoch=len(body._journal)
    # Upstream performs all-plan validation and its aggregate caps BEFORE I/O.
    if engine=='single':
        c=contexts[0]
        result=batch_progressive_current_interval_set(body,proof=c.proof,requests=c.requests,max_reads=max_reads)
        actual=result.source_calls,result.source_bytes
        context_rows=((c,result.status,result.items,result.standalone_equivalent_source_calls,
            result.standalone_equivalent_source_bytes,result.source_calls-result.shared_source_calls,
            result.source_bytes-result.shared_source_bytes,None),)
        sharing=dict(kind='single_calibration',shared_model_and_residual_calls=result.shared_source_calls,
            shared_model_and_residual_bytes=result.shared_source_bytes,source_serializations=result.pool_accounted_source_serializations,
            residual_and_plan_inspected=result.residual_and_plan_inspected)
    else:
        result=(batch_contextual_progressive_sets if engine=='multi'else batch_multi_orientation_progressive_sets)(body,contexts=contexts,max_reads=max_reads)
        actual=result.source_calls,result.source_bytes
        context_rows=tuple((c,r.status,r.items,r.standalone_equivalent_source_calls,r.standalone_equivalent_source_bytes,
            r.actual_new_source_calls,r.actual_new_source_bytes,r.residual_ranks_recomputed)
            for c,r in zip(contexts,result.contexts,strict=True)) if result.contexts else tuple(
            (c,result.status,(),0,0,0,0,None)for c in contexts)
        sharing=dict(kind='multi_calibration'if engine=='multi'else'multi_orientation',shared_model_calls=result.model_source_calls,
            shared_model_bytes=result.model_source_bytes,residual_rank_batches=result.residual_rank_batches)
        if engine=='multi_orientation':
            sharing.update(models_derived=result.models_derived,derived_coefficient_bytes=result.derived_coefficient_bytes)
    if body._owner is not owner or len(body._journal)!=epoch:raise ValueError('source changed during contextual acquisition')
    return context_rows,result,actual,sharing,owner,epoch

def _contextual_shell(contexts,engine,max_reads,context_rows,result,actual,sharing):
    # All outer fields are known from the actual batch before any plan JSON.
    rows=[]
    for c,status,items,calls,bts,new_calls,new_bytes,recomputed in context_rows:
        if items and len(items)!=len(c.requests):raise ValueError('partial returned plan inventory')
        rows.append(dict(key=c.key,status=status,requested_calibration=c.proof.binding_sha,
            requested_model=c.proof.orientation.binding_sha,standalone_equivalent_source_calls=calls,
            standalone_equivalent_source_bytes=bts,actual_new_source_calls=new_calls,
            actual_new_source_bytes=new_bytes,residual_ranks_recomputed=recomputed,plans=[]))
    return dict(version=VERSION,status=result.status,namespace=contexts[0].proof.orientation.namespace,
        requested_engine=engine,max_reads=max_reads,contexts=rows,source_sharing=sharing,
        actual_source_calls=actual[0],actual_source_bytes=actual[1],
        standalone_equivalent_source_calls=result.standalone_equivalent_source_calls,
        standalone_equivalent_source_bytes=result.standalone_equivalent_source_bytes,
        standalone_equivalent_basis='separate_G123_plans'if engine=='single'else'separate_G131_context_batches',
        standalone_plan_source_calls=sum(item.result.source_calls for c,status,items,*rest in context_rows for item in items),
        standalone_plan_source_bytes=sum(item.result.source_bytes for c,status,items,*rest in context_rows for item in items),
        source_authenticated=False,exchangeability_verified=False,factual_match_verified=False,execution_permitted=False)

def _contextual_plan(body,c,q,item,max_reads,owner,epoch,*,_structured=False,_decl_memo=None,_proof_memo=None):
    decl=_declared_plan(c,q,max_reads,_memo=_decl_memo)
    receipt=None;deps=();delta=(0,0)
    if item is not None:
        # Legacy exact G123 receipt shape, except cost labels are
        # explicitly standalone-equivalent, never repeated actual reads.
        args=(body,c.proof,q.query,q.candidates,q.query_group,decl['policy'],item.result,'pooled_round',True,owner,epoch)
        if _structured:
            receipt=_produce_document(*args,_declared_pair=(decl['declared_queries'],decl['declared_plan_refs']),_proof_memo=_proof_memo)
        else:
            receipt=dict(decode(_produce(*args).wire,_MAX_WIRE))
        receipt['standalone_equivalent_source_calls']=receipt.pop('actual_source_calls')
        receipt['standalone_equivalent_source_bytes']=receipt.pop('actual_source_bytes')
        deps=item.residual_and_plan_dependencies
        delta=(item.actual_new_source_calls,item.actual_new_source_bytes)
    return dict(declared=decl,receipt=receipt,residual_and_plan_dependencies=deps,
        actual_new_source_calls=delta[0],actual_new_source_bytes=delta[1])

def issue_contextual_progressive_advisory(body,*,contexts,engine='multi',max_reads=4096):
    context_rows,result,actual,sharing,owner,epoch=_actual_contextual_batch(body,contexts=contexts,engine=engine,max_reads=max_reads)
    doc=_contextual_shell(contexts,engine,max_reads,context_rows,result,actual,sharing);volume=0
    for row,(c,status,items,*rest)in zip(doc['contexts'],context_rows,strict=True):
        for i,q in enumerate(c.requests):
            plan=_contextual_plan(body,c,q,items[i]if items else None,max_reads,owner,epoch)
            volume+=len(encode(plan))
            if volume>_MAX_WIRE:raise ValueError('bounded aggregate contextual advisory bytes')
            row['plans'].append(plan)
    wire=encode(doc)
    if len(wire)>_MAX_WIRE:raise ValueError('bounded contextual advisory wire')
    if body._owner is not owner or len(body._journal)!=epoch:raise ValueError('source changed during contextual advisory')
    return ContextualProgressiveAdvisory(result.status,wire)
