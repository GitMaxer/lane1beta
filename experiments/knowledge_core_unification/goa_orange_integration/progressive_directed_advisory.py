"""Versioned external current progressive directed geometry, never authority."""
from dataclasses import dataclass,field
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from .contrastive_geometry_advisory import _declared
from .geometry_advisory import _proof
from .current_contrastive_atlas import ContrastiveAtlasProof
from .current_progressive_directed import rank_current_progressive_directed

VERSION='goa.progressive-directed-advisory.v1'
QUALIFIED=('numeric_progressive_ranking_only','partial_numeric_progressive_ranking_only','unqualified_query','query_witness_group_overlap')

@dataclass(frozen=True)
class ProgressiveDirectedAdvisory:
    status:str
    wire:bytes
    external_geometry_only:bool=field(default=True,init=False)
    source_authenticated:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def issue_progressive_directed_advisory(body,*,proof,query,candidates,budget_bits,policy='adaptive',engine='round',round_width=8,max_depth=16,stop_when_certified=True,max_reads=4096):
    if type(body)is not KnowledgeBody or type(proof)is not ContrastiveAtlasProof:raise ValueError('explicit current HKB and exact directed model proof')
    owner=body._owner;epoch=len(body._journal)
    result=rank_current_progressive_directed(body,proof=proof,query=query,candidates=candidates,budget_bits=budget_bits,policy=policy,engine=engine,
        round_width=round_width,max_depth=max_depth,stop_when_certified=stop_when_certified,max_reads=max_reads)
    declared,refs=_declared(proof,(),query,candidates);table={}
    def ref(p):
        z=_proof(p)
        if z is None:return None
        k=encode(z)
        if k not in table:table[k]=(len(table),z)
        return table[k][0]
    valid=result.status in QUALIFIED
    support=tuple((ref(p),ref(q))for l,r,p,q in proof.support)if valid else ()
    model=dict(binding=proof.binding_sha,mode=proof.mode,bytes=proof.model.model_bytes,selected_reg=proof.model.regularization,
        selection_mrr=proof.selection_mrr,converged=proof.model.converged,support_refs=support)if valid else None
    ranking=dict(status=result.status,query_source=ref(result.query),rows=tuple(dict(anchor=r.anchor,identity=r.identity,status=r.status,
        source=ref(r.source),depths=r.depths,known_facets=r.known_facets,cell=None if r.cell_packet is None else r.cell_packet.hex(),
        lower=r.lower,upper=r.upper)for r in result.rows),numeric_inventory=result.numeric_inventory,numeric_winner=result.numeric_winner,
        possible=result.possible,binding=result.binding_sha,logical_bits=result.logical_cell_bits,cell_wire_bytes=result.cell_wire_bytes,
        refinement_records=result.refinement_records.hex(),evaluations=result.evaluations,rounds=result.rounds,factual_match_verified=False)
    request=dict(budget_bits=budget_bits,policy=policy,engine=engine,round_width=round_width,max_depth=max_depth,stop_when_certified=stop_when_certified,
        max_reads=max_reads,requested_model=proof.binding_sha,mode=proof.mode,regs=proof.regs,maxiter=proof.maxiter)
    doc=dict(version=VERSION,namespace=proof.namespace,status=result.status,policy=request,declared_queries=declared,declared_plan_refs=refs,
        model=model,source_proofs=tuple(x[1]for x in table.values()),ranking=ranking,actual_source_calls=result.source_calls,
        actual_source_bytes=result.source_bytes,native=dict(status='not_admitted_cross_source_native_boundary',
        native_c_fingerprint=None,native_zap_pin=None,native_role_lease=None,physical_resonance_tick=None,source_association_verified=False,
        old_skill_current_positive=False),source_authenticated=False,factual_match_verified=False,execution_permitted=False)
    wire=encode(doc)
    if len(wire)>8<<20:raise ValueError('bounded progressive directed advisory wire')
    if body._owner is not owner or len(body._journal)!=epoch:raise ValueError('external source changed during progressive directed advisory')
    return ProgressiveDirectedAdvisory(result.status,wire)

def verify_progressive_directed_advisory(body,*,wire,**kwargs):
    if type(wire)is not bytes or not 1<=len(wire)<=8<<20:raise ValueError('bounded progressive directed advisory wire')
    now=issue_progressive_directed_advisory(body,**kwargs)
    return now if now.wire==wire else None
