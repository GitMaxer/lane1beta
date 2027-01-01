"""Conservative decision intervals following source-complete issuance.

These are numerical-error bounds, not statistically calibrated confidence.
Separate proposals from facts; refuse if a distance or uniqueness threshold
could flip within tolerance. The strict result cannot grant execution.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from .complete import CompleteSession
from ..hkb.contract import require
from ..hkb.superposition import TOL
from ..microfield.geometry import VERTICES


@dataclass(frozen=True)
class RouteInterval:
    rank:int
    best:tuple|None
    runner:tuple|None
    uncertainty:tuple[str,...]

@dataclass(frozen=True)
class IntervalRead:
    status:str
    selected:tuple|None
    source_generation:str
    proof_directory:str
    numerical_error:float
    intervals:tuple[RouteInterval,...]
    underlying:object
    execution_permitted:bool=field(default=False,init=False)
    source_authority:bool=field(default=False,init=False)


def error_bound(level_weight):
    require(type(level_weight) in (float,int) and 0<=level_weight<=1,'metric range')
    # Exact ordinal means no level error. If |q'_i-q_i| <= TOL for all three
    # weights, ||(q'-q)@V|| <= TOL sum||v_i||. Max distance of any two simplex
    # points is the max vertex separation. Squared norm difference bounded
    # by 2*diameter*error + error^2. Coverage is discrete, fixed by slot mask.
    v=np.asarray(VERTICES,dtype=np.float64)
    diameter=max(float(np.linalg.norm(a-b)) for a in v for b in v)
    e=TOL*float(np.sum(np.linalg.norm(v,axis=1)))
    return (1.-level_weight)*(2*diameter*e+e*e)/3. + 2e-14


def _clip(s,e):return max(0.,s-e),min(2.,s+e)


def query(session,routes,*,top_k=4,max_pages=64,min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5):
    require(type(session)is CompleteSession and type(top_k)is int and 1<=top_k<=16,'issued complete session and k')
    e=error_bound(level_weight);margin=max(min_margin,1e-8)
    # Full shared page path, at least two candidates retained; scalar pruning
    # uses a differently rounded lower bound. Keep it outside this guard.
    raw=session.query(routes,top_k=max(2,top_k),max_pages=max_pages,min_coverage=min_coverage,
                      min_margin=min_margin,max_score=max_score,level_weight=level_weight,mode='shared')
    intervals=[];any_uncertain=False
    for i,branch in enumerate(raw.route_outputs):
        if not branch.hits:
            intervals.append(RouteInterval(i,None,None,()));continue
        best=branch.hits[0];other=branch.hits[1] if len(branch.hits)>1 else None
        b=_clip(best.distance,e);runner=None if other is None else _clip(other.distance,e)
        reasons=[]
        if b[0]<=max_score<b[1]:reasons.append('distance_threshold')
        if runner is not None and branch.status=='candidate_only' and runner[0]-b[1]<=margin:
            reasons.append('uniqueness_margin')
        if reasons:any_uncertain=True
        intervals.append(RouteInterval(i,b,runner,tuple(reasons)))
    status='numerical_abstain' if any_uncertain and raw.status=='candidate_only' else raw.status
    selected=raw.selected if status=='candidate_only' else None
    # Never leave a usable nested selection in an outer numerical refusal.
    if status=='numerical_abstain':
        raw=replace(raw,status=status,selected=None,route_outputs=tuple(replace(x,status='numerical_abstain',candidate=None) if x.status=='candidate_only' else x for x in raw.route_outputs))
    return IntervalRead(status,selected,session.issued.generation,session.issued.directory_pin,e,tuple(intervals),raw)
