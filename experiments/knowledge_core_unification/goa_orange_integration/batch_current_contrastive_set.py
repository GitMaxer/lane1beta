"""One current model and third residual proof for explicit calibrated rank plans."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.contract import encode
from .current_contrastive_set import CurrentSetProof,_requests,_derive
from .batch_current_contrastive import ContrastiveRankRequest,batch_rank_current_contrastive
from .candidate_set_calibration import apply_candidate_set

@dataclass(frozen=True)
class CalibratedSetRequest:
    query:object
    candidates:tuple
    query_group:int

@dataclass(frozen=True)
class CalibratedSetItem:
    status:str
    candidates:tuple
    ranking:object
    proof_sha:str|None
    binding_sha:str|None
    exchangeability_verified:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class CalibratedSetBatch:
    status:str
    results:tuple
    source_calls:int
    source_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def batch_project_current_contrastive_set(body,*,proof,requests,max_reads=4096):
    if type(proof)is not CurrentSetProof or type(requests)is not tuple or not 1<=len(requests)<=64 or any(type(r)is not CalibratedSetRequest or type(r.query_group)is not int or not 0<=r.query_group<2**31 for r in requests):
        raise ValueError('bounded typed calibrated ranking batch')
    residual=_requests(proof.orientation,proof.residual)
    if len(residual)+len(requests)>64:raise ValueError('aggregate calibrated rank plan cap')
    support_groups={p.group for p in (*proof.orientation.fit,*proof.orientation.select,*proof.residual)}
    anchors={p.left.anchor for p in proof.residual};ids={p.left.identity for p in proof.residual}
    for r in requests:
        if r.query_group in support_groups or type(r.candidates)is not tuple or not r.candidates:raise ValueError('held group or inventory overlaps calibration')
        if any(p.anchor in anchors or p.identity in ids for p in (r.query,*r.candidates)):raise ValueError('held query/calibration endpoint overlap')
    packed=(*residual,*(ContrastiveRankRequest(r.query,r.candidates)for r in requests))
    epoch=(body._owner,len(body._journal))
    actual=batch_rank_current_contrastive(body,proof=proof.orientation,requests=packed,max_reads=max_reads)
    def out(status,rows=()):return CalibratedSetBatch(status,rows,actual.source_calls,actual.source_bytes)
    if body._owner is not epoch[0] or len(body._journal)!=epoch[1]:raise ValueError('current source changed during calibrated batch')
    if actual.status!='complete':return out(actual.status)
    status,now=_derive(proof.orientation,proof.residual,actual.rankings[:len(residual)],proof.calibration.mode,proof.calibration.risk)
    if now!=proof:return out('stale_or_unqualified_residual')
    seen=set(g for row in proof.residual_sources for g in row);results=[]
    for req,ranked in zip(requests,actual.rankings[len(residual):],strict=True):
        if ranked.status!='numeric_ranking_only':
            results.append(CalibratedSetItem('unresolved_candidate_inventory',(),ranked,None,None));continue
        groups={pin[2]for s in (ranked.query,*(v.source for v in ranked.rows))for pin in s.pins}
        if groups&seen:
            results.append(CalibratedSetItem('query_residual_witness_overlap',(),ranked,None,None));continue
        selected=apply_candidate_set(proof.calibration,candidates=tuple(z.anchor for z in ranked.rows),distances=tuple(z.distance for z in ranked.rows))
        digest=sha256(encode(dict(version='goa.current-contrastive-set-projection.v1',cal=proof.binding_sha,rank=ranked.binding_sha,group=req.query_group,candidates=selected.candidates))).hexdigest()
        results.append(CalibratedSetItem(selected.status,selected.candidates,ranked,proof.binding_sha,digest))
    if body._owner is not epoch[0] or len(body._journal)!=epoch[1]:raise ValueError('current source changed during calibrated batch')
    return out('complete',tuple(results))
