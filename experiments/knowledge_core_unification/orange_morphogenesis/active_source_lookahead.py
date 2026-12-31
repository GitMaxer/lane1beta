"""M346 bounded receding-horizon advisory source request selection.
No information about unobserved subjects' contents: optimize coverage of
currently qualified blocked frontiers only. A complete current frontier
may expose further unknowns later; estimated gains are not promises.
"""
from dataclasses import dataclass
from itertools import combinations
from .active_source_discovery import plan_missing_sources
@dataclass(frozen=True)
class LookaheadPlan:
    owner_pin:str
    queries:tuple
    horizon:int
    candidate_limit:int
    subjects:tuple
    estimated_frontiers_resolved:int
    estimated_progress:float
    execution_permitted:bool=False

def plan_lookahead(owner,queries,*,expected_pin,horizon=3,candidate_limit=24):
    if type(horizon)is not int or not 1<=horizon<=3 or type(candidate_limit)is not int or not horizon<=candidate_limit<=32:raise ValueError('bounded lookahead')
    with owner._lock:
        base=plan_missing_sources(owner,queries,expected_pin=expected_pin)
        if base is None:return None
        if not base.ranked:return LookaheadPlan(expected_pin,queries,horizon,candidate_limit,(),0,0.)
        rank={v.subject:i for i,v in enumerate(base.ranked)};front=[]
        for root,roles in queries:
            x=owner.query(root,roles,expected_pin=expected_pin)
            if x.status!='unresolved' or any(reason!='unobserved' for _,_,reason in x.unresolved):continue
            s=frozenset(p[-1] for _,p,reason in x.unresolved if reason=='unobserved' and p)
            if s:front.append(s)
        # Cover both immediate-gain and blocked-frequency contenders,
        # without selecting from a hidden observation inventory.
        freq=sorted(base.ranked,key=lambda v:(-v.blocked_paths,-v.queries,v.subject));cand=[]
        for i in range(len(base.ranked)):
            for v in (base.ranked[i],freq[i]):
                if v.subject not in cand:cand.append(v.subject)
                if len(cand)==candidate_limit:break
            if len(cand)==candidate_limit:break
        # Exact within explicitly bounded candidates/horizon. Smaller
        # remaining fronts first encourages actual completion; progress
        # tie-break handles fronts larger than this horizon.
        best=None
        for items in combinations(cand,min(horizon,len(cand))):
            S=frozenset(items);done=sum(f<=S for f in front);progress=sum(len(f&S)/len(f) for f in front)
            order=tuple(sorted(items,key=lambda v:rank[v]));key=(done,progress,tuple(-rank[v] for v in order))
            if best is None or key>best[0]:best=(key,order,done,progress)
        return LookaheadPlan(expected_pin,queries,horizon,candidate_limit,best[1],best[2],best[3])
def verify_lookahead(owner,plan,*,expected_pin):
    return type(plan)is LookaheadPlan and not plan.execution_permitted and plan.owner_pin==expected_pin and plan_lookahead(owner,plan.queries,expected_pin=expected_pin,horizon=plan.horizon,candidate_limit=plan.candidate_limit)==plan
