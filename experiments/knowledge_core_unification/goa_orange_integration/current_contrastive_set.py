"""Current explicit grouped calibration of numeric contrastive candidate sets."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.contract import encode
from .current_fpe_alignment import FPEAnchorPair
from .current_contrastive_atlas import ContrastiveAtlasProof
from .batch_current_contrastive import ContrastiveRankRequest,batch_rank_current_contrastive
from .union_current_contrastive import union_rank_current_contrastive
from .candidate_set_calibration import CandidateSetCalibration,RankedObservation,fit_candidate_set,apply_candidate_set

@dataclass(frozen=True)
class CurrentSetProof:
    orientation:ContrastiveAtlasProof
    residual:tuple
    calibration:CandidateSetCalibration
    residual_bindings:tuple
    residual_sources:tuple
    residual_evidence:tuple
    residual_evidence_refs:tuple
    binding_sha:str
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class CurrentSetFit:
    status:str
    proof:CurrentSetProof|None
    source_calls:int
    source_bytes:int
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class CurrentSetProjection:
    status:str
    candidates:tuple
    ranking:object
    proof_sha:str|None
    binding_sha:str|None
    source_calls:int
    source_bytes:int
    exchangeability_verified:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _requests(model,residual):
    if type(model)is not ContrastiveAtlasProof or type(residual)is not tuple or not 1<=len(residual)<=63:
        raise ValueError('bounded third paired group calibration inventory')
    if any(type(p)is not FPEAnchorPair or type(p.group)is not int or not 0<=p.group<2**31 for p in residual):
        raise ValueError('typed explicit residual observation pairs')
    support=(*model.fit,*model.select)
    if {p.group for p in residual}&{p.group for p in support} or len({p.left.anchor for p in (*support,*residual)})!=len(support)+len(residual) or len({p.left.identity for p in (*support,*residual)})!=len(support)+len(residual):
        raise ValueError('residual model support identity/group overlap')
    if any((p.left.anchor,p.left.identity)!=(p.right.anchor,p.right.identity)for p in residual):
        raise ValueError('actual paired shared endpoint required')
    groups={}
    for p in residual:groups.setdefault(p.group,[]).append(p)
    if any(not 2<=len(v)<=16 for v in groups.values()):raise ValueError('explicit competing residual group endpoints')
    return tuple(ContrastiveRankRequest(p.left,tuple(x.right for x in groups[p.group]))for p in residual)

def _derive(model,residual,rankings,mode,risk):
    rows=[];seen={};bindings=[];sources=[];evidence={};evidence_refs=[]
    for p,z in zip(residual,rankings,strict=True):
        if z.status!='numeric_ranking_only' or z.identity_matches!=(p.right.anchor,):
            return 'unqualified_residual_pair',None
        source_groups={pin[2]for s in (z.query,*(r.source for r in z.rows))for pin in s.pins}
        for g in source_groups:
            if g in seen and seen[g]!=p.group:return 'dependent_residual_groups',None
            seen[g]=p.group
        rows.append(RankedObservation(str(p.group),tuple(v.anchor for v in z.rows),tuple(v.distance for v in z.rows),p.right.anchor))
        bindings.append(z.binding_sha);sources.append(tuple(sorted(source_groups)))
        refs=[]
        for p0 in (z.query,*(r.source for r in z.rows)):
            if p0 not in evidence:evidence[p0]=len(evidence)
            refs.append(evidence[p0])
        evidence_refs.append(tuple(refs))
    calibrated=fit_candidate_set(tuple(rows),mode=mode,risk=risk)
    digest=sha256(encode(dict(version='goa.current-contrastive-set.v1',model=model.binding_sha,residual_bindings=tuple(bindings),residual_actual_groups=tuple(sources),calibrated=calibrated.identity_sha))).hexdigest()
    proof=CurrentSetProof(model,residual,calibrated,tuple(bindings),tuple(sources),tuple(evidence),tuple(evidence_refs),digest)
    return ('insufficient_groups_full_set'if calibrated.threshold is None else'candidate_set_calibration_only'),proof

def _run_batch(body,proof,requests,max_reads,engine):
    if engine=='legacy':return batch_rank_current_contrastive(body,proof=proof,requests=requests,max_reads=max_reads)
    if engine=='union':return union_rank_current_contrastive(body,proof=proof,requests=requests,max_reads=max_reads).batch
    raise ValueError('explicit current contrastive batch engine')

def calibrate_current_contrastive_set(body,*,orientation,residual,mode='rank',risk=(1,10),max_reads=4096,engine='legacy'):
    req=_requests(orientation,residual)
    if mode not in ('rank','gap','normalized_gap')or type(risk)is not tuple or len(risk)!=2 or any(type(x)is not int for x in risk)or not 0<risk[0]<risk[1]<=10000:raise ValueError('bounded candidate set calibration policy')
    actual=_run_batch(body,orientation,req,max_reads,engine)
    if actual.status!='complete':return CurrentSetFit(actual.status,None,actual.source_calls,actual.source_bytes)
    status,cal=_derive(orientation,residual,actual.rankings,mode,risk)
    return CurrentSetFit(status,cal,actual.source_calls,actual.source_bytes)

def project_current_contrastive_set(body,*,proof,query,candidates,query_group,max_reads=4096,engine='legacy'):
    if type(proof)is not CurrentSetProof or type(query_group)is not int or not 0<=query_group<2**31:raise ValueError('typed current finite-set query')
    req=_requests(proof.orientation,proof.residual)
    if query_group in {p.group for p in (*proof.orientation.fit,*proof.orientation.select,*proof.residual)}:raise ValueError('query calibration group overlap')
    residual_anchors={p.left.anchor for p in proof.residual};residual_ids={p.left.identity for p in proof.residual}
    if type(candidates)is not tuple or any(r.anchor in residual_anchors or r.identity in residual_ids for r in (query,*candidates)):
        raise ValueError('query/calibration endpoint overlap')
    actual=_run_batch(body,proof.orientation,(*req,ContrastiveRankRequest(query,candidates)),max_reads,engine)
    def denied(status,ranking=None):return CurrentSetProjection(status,(),ranking,None,None,actual.source_calls,actual.source_bytes)
    if actual.status!='complete':return denied(actual.status)
    status,now=_derive(proof.orientation,proof.residual,actual.rankings[:-1],proof.calibration.mode,proof.calibration.risk)
    if now!=proof:return denied('stale_or_unqualified_residual')
    ranked=actual.rankings[-1]
    if ranked.status!='numeric_ranking_only':return denied('unresolved_candidate_inventory',ranked)
    source_groups={pin[2]for s in (ranked.query,*(v.source for v in ranked.rows))for pin in s.pins}
    if source_groups&set(g for row in proof.residual_sources for g in row):return denied('query_residual_witness_overlap',ranked)
    selected=apply_candidate_set(proof.calibration,candidates=tuple(z.anchor for z in ranked.rows),distances=tuple(z.distance for z in ranked.rows))
    digest=sha256(encode(dict(version='goa.current-contrastive-set-projection.v1',cal=proof.binding_sha,rank=ranked.binding_sha,group=query_group,candidates=selected.candidates))).hexdigest()
    return CurrentSetProjection(selected.status,selected.candidates,ranked,proof.binding_sha,digest,actual.source_calls,actual.source_bytes)
