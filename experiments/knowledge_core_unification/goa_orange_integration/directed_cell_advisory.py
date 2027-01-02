"""Versioned external directed-cell advisory, independently reissued from HKB.

This binds explicit computation policy and observed proof, never native C/ZAP,
source authentication, factual match, or permission to schedule a receiver.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from .contrastive_geometry_advisory import _declared
from .geometry_advisory import _proof
from .current_contrastive_atlas import ContrastiveAtlasProof
from .current_directed_cell_ranking import rank_current_directed_cells

VERSION='goa.directed-cell-advisory.v1'
QUALIFIED=('numeric_cell_ranking_only','partial_numeric_cell_ranking_only','unqualified_query','query_witness_group_overlap')

@dataclass(frozen=True)
class DirectedCellAdvisory:
    status:str
    wire:bytes
    external_geometry_only:bool=field(default=True,init=False)
    source_authenticated:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def issue_directed_cell_advisory(body,*,proof,query,candidates,depths,engine='fast',exact_anchors=(),max_reads=4096):
    if type(body)is not KnowledgeBody or type(proof)is not ContrastiveAtlasProof:
        raise ValueError('explicit current HKB and exact directed model proof')
    owner=body._owner;epoch=len(body._journal)
    result=rank_current_directed_cells(body,proof=proof,query=query,candidates=candidates,depths=depths,engine=engine,exact_anchors=exact_anchors,max_reads=max_reads)
    declared,refs=_declared(proof,(),query,candidates)
    table={}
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
        lower=r.lower,upper=r.upper,box_lower=r.box_lower,box_upper=r.box_upper,exact_score=r.exact_score)for r in result.rows),
        numeric_winner=result.numeric_winner,possible=result.possible,box_winner=result.box_winner,binding=result.binding_sha,
        logical_bits=result.logical_cell_bits,cell_wire_bytes=result.cell_wire_bytes,exact_local_scores=result.exact_local_scores,
        factual_match_verified=False)
    policy=dict(engine=engine,requested_depths=depths,exact_anchors=exact_anchors,max_reads=max_reads,
        requested_model=proof.binding_sha,mode=proof.mode,regs=proof.regs,maxiter=proof.maxiter)
    doc=dict(version=VERSION,namespace=proof.namespace,status=result.status,policy=policy,declared_queries=declared,declared_plan_refs=refs,
        model=model,source_proofs=tuple(x[1]for x in table.values()),ranking=ranking,actual_source_calls=result.source_calls,
        actual_source_bytes=result.source_bytes,native=dict(status='not_admitted_cross_source_native_boundary',
        native_c_fingerprint=None,native_zap_pin=None,native_role_lease=None,physical_resonance_tick=None,source_association_verified=False,
        old_skill_current_positive=False),source_authenticated=False,factual_match_verified=False,execution_permitted=False)
    wire=encode(doc)
    if len(wire)>8<<20:raise ValueError('bounded directed cell advisory wire')
    if body._owner is not owner or len(body._journal)!=epoch:raise ValueError('external source changed during directed advisory')
    return DirectedCellAdvisory(result.status,wire)

def verify_directed_cell_advisory(body,*,wire,**kwargs):
    if type(wire)is not bytes or not 1<=len(wire)<=8<<20:raise ValueError('bounded directed cell advisory wire')
    now=issue_directed_cell_advisory(body,**kwargs)
    return now if now.wire==wire else None
