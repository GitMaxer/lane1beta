"""One current explicit role-refinement batch, no cross-call source cache."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..goa_orange.cross_space import RegionSpec
from .observed_facet_bounds import FacetRequest,_bounded_name
from .role_refinement import RoleBlock,_prepare_role_plan,_run_role_plan

@dataclass(frozen=True)
class RoleBatchRequest:
    blocks:tuple
    budget:int
    policy:str='best_first'
    engine:str='prepared'
    shared_query:bool=False
    star_byte_cap:int=1<<20
    star_comparison_cap:int=4096
    star_engine:str='fresh'
    star_ceiling:bool=False

@dataclass(frozen=True)
class RoleBatchResult:
    namespace:str
    results:tuple
    actual_calls:int
    actual_inspected:int
    actual_receipt_bytes:int
    logical_calls:int
    logical_inspected:int
    logical_receipt_bytes:int
    canonical_inventory:int
    actual_order:tuple
    execution_permitted:bool=field(default=False,init=False)

def refine_role_batch(body,*,namespace,requests,engine='reference'):
    """Validate all bounded typed plans, then share only current exact Frames
    within the single caller-serialized body read. Per-plan logical counters
    are unchanged; actual physical HKB calls are accounted separately.
    """
    if engine not in ('reference','prepared_union'):raise ValueError('known batch preparation engine required')
    coalesced=engine=='prepared_union'
    if type(body)is not KnowledgeBody or type(requests)is not tuple or not 1<=len(requests)<=64 or any(type(r)is not RoleBatchRequest for r in requests):
        raise ValueError('bounded explicit role batch required')
    _bounded_name(namespace)
    raw=scope=count=0
    # Resource guard before any query parse, even if an individual plan
    # would have passed its own limit. Repeated raw bytes count here.
    for req in requests:
        if type(req.blocks)is not tuple or not 1<=len(req.blocks)<=8:raise ValueError('bounded typed role blocks')
        for block in req.blocks:
            if type(block)is not RoleBlock or type(block.spec)is not RegionSpec or type(block.candidates)is not tuple or not 1<=len(block.candidates)<=256:raise ValueError('typed explicit role block')
            for r in (block.query,*block.candidates):
                if type(r)is not FacetRequest or type(r.packet)is not bytes:raise ValueError('typed explicit role packet')
                raw+=len(r.packet);count+=1
                if raw>16<<20 or count>16384:raise ValueError('aggregate raw role batch cap')
            scope+=sum(len(p)for p in block.spec.packets)
            if scope>16<<20:raise ValueError('aggregate role scope byte cap')
    plans=[];union=set()
    pure=dict(batch_parse={},batch_hash={},batch_roles={})if coalesced else {}
    for r in requests:
        p=_prepare_role_plan(body,namespace=namespace,blocks=r.blocks,budget=r.budget,policy=r.policy,engine=r.engine,shared_query=r.shared_query,star_byte_cap=r.star_byte_cap,star_comparison_cap=r.star_comparison_cap,star_engine=r.star_engine,star_ceiling=r.star_ceiling,**pure)
        plans.append(p);union.update(p.expect)
        if len(union)>4096:raise ValueError('canonical source union cap')
    # Never returned, never saved, never shared across body instances.
    frames={};meta={}if coalesced else None;results=tuple(_run_role_plan(body,p,shared_frames=frames,shared_metadata=meta)for p in plans)
    return RoleBatchResult(namespace,results,len(frames),sum(r.frame.inspected for r in frames.values()),sum(len(p)+(meta[p][2]if coalesced else len(r.frame.wire()))for p,r in frames.items()),sum(r.hkb_calls for r in results),sum(r.hkb_inspected for r in results),sum(r.receipt_bytes for r in results),len(union),tuple(sha256(p).hexdigest()for p in frames))
