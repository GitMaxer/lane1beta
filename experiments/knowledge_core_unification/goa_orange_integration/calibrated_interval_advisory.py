"""Versioned external current calibrated interval sets (G120/G121/G123).

Possible and guaranteed NUMERIC inclusion are not factual correctness,
exchangeability verification, source authority or native receiver admission.
"""
from dataclasses import dataclass,field
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from .contrastive_geometry_advisory import _declared
from .geometry_advisory import _proof
from .role_refinement import BlockEvidence
from .current_contrastive_set import CurrentSetProof
from .current_interval_candidate_set import lift_current_interval_set
from .pooled_current_interval_set import pooled_lift_current_interval_set
from .current_progressive_interval_set import progressive_current_interval_set

FIXED_VERSION='goa.calibrated-interval-advisory.v1'
PROGRESSIVE_VERSION='goa.calibrated-progressive-interval-advisory.v1'

@dataclass(frozen=True)
class CalibratedIntervalAdvisory:
    status:str
    wire:bytes
    external_geometry_only:bool=field(default=True,init=False)
    exchangeability_verified:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _produce_document(body,proof,query,candidates,query_group,policy,result,actual_engine,progressive,owner,epoch,*,_declared_pair=None,_proof_memo=None):
    # Private actual-result serialization seam. Optional caches only retain
    # exact declaration/evidence metadata within the caller's current batch.
    m=proof.orientation;declared,refs=_declared(m,proof.residual,query,candidates)if _declared_pair is None else _declared_pair;table={}
    def ref(p):
        if p is None:return None
        key=p if _proof_memo is not None and type(p)is BlockEvidence else None
        cached=_proof_memo.get(key)if key is not None else None
        if cached is None:
            z=_proof(p);k=encode(z)
            if key is not None:
                if len(_proof_memo)>=16384:raise ValueError('bounded call-local proof metadata cache')
                _proof_memo[key]=(k,z)
        else:k,z=cached
        if k not in table:table[k]=(len(table),z)
        return table[k][0]
    valid=result.proof_sha==proof.binding_sha and result.binding_sha is not None
    support=tuple((ref(p),ref(q))for l,r,p,q in m.support)if valid else ()
    model=dict(binding=m.binding_sha,mode=m.mode,bytes=m.model.model_bytes,selected_reg=m.model.regularization,
        selection_mrr=m.selection_mrr,converged=m.model.converged,support_refs=support)if valid else None
    cal=None
    if valid:
        indexes=tuple(ref(p)for p in proof.residual_evidence)
        cal=dict(binding=proof.binding_sha,risk=proof.calibration.risk,mode=proof.calibration.mode,threshold=proof.calibration.threshold,
            group_count=len(proof.calibration.groups),groups=proof.calibration.groups,rank=proof.calibration.order_rank,
            calibration_identity=proof.calibration.identity_sha,residual_bindings=proof.residual_bindings,residual_sources=proof.residual_sources,
            residual_source_refs=tuple(tuple(indexes[i]for i in rr)for rr in proof.residual_evidence_refs),exchangeability_verified=False)
    def row(r):
        return dict(anchor=r.anchor,identity=r.identity,status=r.status,source=ref(r.source),known_facets=r.known_facets,depths=r.depths,
            cell=None if r.cell_packet is None else r.cell_packet.hex(),lower=r.lower,upper=r.upper)
    if progressive:
        ranked=dict(query_source=ref(result.query),rows=tuple(row(r)for r in result.rows),numeric_inventory=result.numeric_inventory,
            logical_bits=result.logical_cell_bits,cell_wire_bytes=result.cell_wire_bytes,round_wire=result.round_wire.hex(),
            evaluations=result.evaluations,rounds=result.rounds)
    else:
        z=result.ranking
        ranked=None if z is None else dict(status=z.status,query_source=ref(z.query),rows=tuple(dict(row(r),box_lower=r.box_lower,box_upper=r.box_upper,
            exact_score=r.exact_score)for r in z.rows),numeric_winner=z.numeric_winner,possible=z.possible,box_winner=z.box_winner,
            binding=z.binding_sha,logical_bits=z.logical_cell_bits,cell_wire_bytes=z.cell_wire_bytes,exact_local_scores=z.exact_local_scores)
    if valid and ranked is not None:
        # Even with insufficient residual groups, an unresolved actual
        # relation cannot be upgraded to guaranteed inclusion.
        unresolved=any(r['status']not in ('numeric_interval_only','exact_numeric_score_only')for r in ranked['rows'])
        if unresolved and (result.status!='unresolved_candidate_inventory' or result.guaranteed_numeric_inclusion or result.exact_numeric_set
                or result.possible!=tuple(r.anchor for r in candidates)):
            raise ValueError('unresolved actual interval relation cannot assert guaranteed inclusion')
    doc=dict(version=PROGRESSIVE_VERSION if progressive else FIXED_VERSION,namespace=m.namespace,status=result.status,query_group=query_group,
        policy=policy,actual_source_engine=actual_engine,declared_queries=declared,declared_plan_refs=refs,model=model,calibration=cal,
        source_proofs=tuple(x[1]for x in table.values()),ranking=ranked,
        projection=dict(proof_sha=result.proof_sha,binding=result.binding_sha,current_calibrated_projection=valid,
            unresolved_declared_inventory=tuple(r.anchor for r in candidates)if not valid or result.status=='unresolved_candidate_inventory'else (),possible=result.possible,
            guaranteed_numeric_inclusion=result.guaranteed_numeric_inclusion,exact_numeric_set=result.exact_numeric_set),
        actual_source_calls=result.source_calls,actual_source_bytes=result.source_bytes,
        native=dict(status='not_admitted_cross_source_native_boundary',native_c_fingerprint=None,native_zap_pin=None,native_role_lease=None,
            physical_resonance_tick=None,source_association_verified=False,old_skill_current_positive=False),
        source_authenticated=False,exchangeability_verified=False,factual_match_verified=False,execution_permitted=False)
    if body._owner is not owner or len(body._journal)!=epoch:raise ValueError('external source changed during calibrated interval advisory')
    return doc

def _produce(body,proof,query,candidates,query_group,policy,result,actual_engine,progressive,owner,epoch):
    doc=_produce_document(body,proof,query,candidates,query_group,policy,result,actual_engine,progressive,owner,epoch)
    wire=encode(doc)
    if len(wire)>8<<20:raise ValueError('bounded calibrated interval advisory wire')
    if body._owner is not owner or len(body._journal)!=epoch:raise ValueError('external source changed during calibrated interval advisory')
    return CalibratedIntervalAdvisory(result.status,wire)

def _base_policy(proof,max_reads):
    return dict(requested_calibration=proof.binding_sha,requested_model=proof.orientation.binding_sha,mode=proof.orientation.mode,
        regs=proof.orientation.regs,maxiter=proof.orientation.maxiter,risk=proof.calibration.risk,calibration_mode=proof.calibration.mode,max_reads=max_reads)

def issue_calibrated_interval_advisory(body,*,proof,query,candidates,query_group,depths,engine='fast',source_engine='pooled',calibration_engine='union',exact_anchors=(),max_reads=4096):
    if type(body)is not KnowledgeBody or type(proof)is not CurrentSetProof or source_engine not in ('pooled','separate')or calibration_engine not in ('legacy','union')or(source_engine=='pooled'and calibration_engine!='union'):
        raise ValueError('explicit current calibrated interval source policy')
    owner=body._owner;epoch=len(body._journal)
    args=dict(proof=proof,query=query,candidates=candidates,query_group=query_group,depths=depths,engine=engine,exact_anchors=exact_anchors,max_reads=max_reads)
    if source_engine=='pooled':
        z=pooled_lift_current_interval_set(body,**args);result=z.result;actual=z.engine
    else:
        result=lift_current_interval_set(body,**args,calibration_engine=calibration_engine);actual='separate_'+calibration_engine
    policy=dict(_base_policy(proof,max_reads),engine=engine,source_engine=source_engine,calibration_engine=calibration_engine,
        requested_depths=depths,exact_anchors=exact_anchors)
    return _produce(body,proof,query,candidates,query_group,policy,result,actual,False,owner,epoch)

def issue_calibrated_progressive_advisory(body,*,proof,query,candidates,query_group,budget_bits,policy='adaptive',round_width=8,max_depth=16,stop_when_converged=True,max_reads=4096):
    if type(body)is not KnowledgeBody or type(proof)is not CurrentSetProof:raise ValueError('explicit current calibrated progressive owner/proof')
    owner=body._owner;epoch=len(body._journal)
    result=progressive_current_interval_set(body,proof=proof,query=query,candidates=candidates,query_group=query_group,budget_bits=budget_bits,
        policy=policy,round_width=round_width,max_depth=max_depth,stop_when_converged=stop_when_converged,max_reads=max_reads)
    requested=dict(_base_policy(proof,max_reads),engine='round',source_engine='pooled',budget_bits=budget_bits,policy=policy,round_width=round_width,
        max_depth=max_depth,stop_when_converged=stop_when_converged)
    return _produce(body,proof,query,candidates,query_group,requested,result,'pooled_round',True,owner,epoch)

def verify_calibrated_interval_advisory(body,*,wire,**kwargs):
    if type(wire)is not bytes or not 1<=len(wire)<=8<<20:raise ValueError('bounded calibrated interval advisory')
    now=issue_calibrated_interval_advisory(body,**kwargs);return now if now.wire==wire else None

def verify_calibrated_progressive_advisory(body,*,wire,**kwargs):
    if type(wire)is not bytes or not 1<=len(wire)<=8<<20:raise ValueError('bounded calibrated progressive advisory')
    now=issue_calibrated_progressive_advisory(body,**kwargs);return now if now.wire==wire else None
