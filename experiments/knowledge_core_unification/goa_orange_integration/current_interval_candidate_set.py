"""Current source-cell interval lift of an independently current calibrated numeric set."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.contract import encode
from .current_contrastive_set import CurrentSetProof,_requests,calibrate_current_contrastive_set
from .current_contrastive_atlas import _prepare_rank
from .current_directed_cell_ranking import rank_current_directed_cells
from .interval_candidate_set import lift_candidate_set

@dataclass(frozen=True)
class CurrentIntervalSet:
    status:str
    possible:tuple
    guaranteed_numeric_inclusion:tuple
    exact_numeric_set:bool
    ranking:object
    proof_sha:str|None
    binding_sha:str|None
    source_calls:int
    source_bytes:int
    exchangeability_verified:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _plan(body,proof,query,candidates,query_group,max_reads):
    if type(proof)is not CurrentSetProof or type(query_group)is not int or not 0<=query_group<2**31 or type(max_reads)is not int or not 1<=max_reads<=4096:raise ValueError('typed current finite-set query and read quota')
    req=_requests(proof.orientation,proof.residual)
    if query_group in {p.group for p in (*proof.orientation.fit,*proof.orientation.select,*proof.residual)}:raise ValueError('query calibration group overlap')
    ra={p.left.anchor for p in proof.residual};ri={p.left.identity for p in proof.residual}
    if type(candidates)is not tuple or not candidates or any(r.anchor in ra or r.identity in ri for r in (query,*candidates)):raise ValueError('query/calibration endpoint overlap')
    # Explicit aggregate preflight across both current reissues. Count each
    # actual canonical stage separately, even model support is repeated.
    residual_packets=set()
    for r in req:
        _,pks=_prepare_rank(body,proof.orientation,r.query,r.candidates,max_reads);residual_packets|=pks
    _,held_packets=_prepare_rank(body,proof.orientation,query,candidates,max_reads)
    return len(residual_packets),len(held_packets)

def lift_current_interval_set(body,*,proof,query,candidates,query_group,depths,engine='fast',calibration_engine='union',exact_anchors=(),max_reads=4096):
    if engine not in ('fast','rational')or calibration_engine not in ('legacy','union'):raise ValueError('explicit interval and current calibration engine')
    res_count,held_count=_plan(body,proof,query,candidates,query_group,max_reads)
    # Validate direct rank policy before any source access, even if stale.
    from .current_directed_cell_ranking import _depths
    _depths(proof.orientation,candidates,depths)
    if type(exact_anchors)is not tuple or len(set(exact_anchors))!=len(exact_anchors)or any(z not in {r.anchor for r in candidates}for z in exact_anchors):raise ValueError('explicit exact readback policy')
    if res_count+held_count>max_reads:return CurrentIntervalSet('insufficient_read_budget',(),(),False,None,None,None,0,0)
    owner=body._owner;epoch=len(body._journal)
    def guard():
        if body._owner is not owner or len(body._journal)!=epoch:raise ValueError('current source changed during interval calibration and ranking')
    actual=calibrate_current_contrastive_set(body,orientation=proof.orientation,residual=proof.residual,mode=proof.calibration.mode,risk=proof.calibration.risk,max_reads=res_count,engine=calibration_engine);guard()
    if actual.proof!=proof:return CurrentIntervalSet('stale_or_unqualified_residual',(),(),False,None,None,None,actual.source_calls,actual.source_bytes)
    rank=rank_current_directed_cells(body,proof=proof.orientation,query=query,candidates=candidates,depths=depths,engine=engine,exact_anchors=exact_anchors,max_reads=held_count);guard()
    calls=actual.source_calls+rank.source_calls;size=actual.source_bytes+rank.source_bytes
    if not rank.query or not rank.rows:return CurrentIntervalSet(rank.status,(),(),False,rank,None,None,calls,size)
    # Only current, independently disjoint residual and held reported groups.
    source_groups={pin[2]for s in (rank.query,*(v.source for v in rank.rows))for pin in s.pins}
    if source_groups&set(g for row in proof.residual_sources for g in row):return CurrentIntervalSet('query_residual_witness_overlap',(),(),False,rank,None,None,calls,size)
    numeric=lift_candidate_set(proof.calibration,candidates=tuple(r.anchor for r in rank.rows),lower=tuple(r.lower for r in rank.rows),upper=tuple(r.upper for r in rank.rows))
    binding=sha256(encode(dict(version='goa.current-interval-set.v1',cal=proof.binding_sha,held=rank.binding_sha,group=query_group,possible=numeric.possible,guaranteed_numeric_inclusion=numeric.guaranteed_numeric_inclusion,exact_numeric_set=numeric.exact_numeric_set))).hexdigest()
    guard()
    return CurrentIntervalSet(numeric.status,numeric.possible,numeric.guaranteed_numeric_inclusion,numeric.exact_numeric_set,rank,proof.binding_sha,binding,calls,size)
