"""M345 source-current uncertainty driven observation requests.
Plan from actual qualified path frontiers, not hidden source contents.
Only unobserved source subjects are requesting observation; an unresolved
HDC read or frontier cap is not evidence that a source is absent.
A plan is advisory, never invents or admits a fact.
"""
from dataclasses import dataclass
from collections import Counter
from .typed_relation_composition import TypedRelationComposition
@dataclass(frozen=True)
class SourceRequest:
    subject:str
    immediate_query_gain:int
    weighted_progress:float
    blocked_paths:int
    queries:int
@dataclass(frozen=True)
class DiscoveryPlan:
    owner_pin:str
    requests:tuple
    ranked:tuple
    execution_permitted:bool=False

def plan_missing_sources(owner,queries,*,expected_pin):
    if type(owner)is not TypedRelationComposition or type(queries)is not tuple or not 1<=len(queries)<=512 or len(set(queries))!=len(queries):raise ValueError('bounded unique source questions')
    with owner._lock:
        if expected_pin!=owner.pin():return None
        stats={}
        for root,roles in queries:
            x=owner.query(root,roles,expected_pin=expected_pin)
            if x is None:return None
            if x.status!='unresolved':continue
            counts=Counter(p[-1] for _,p,s in x.unresolved if s=='unobserved' and p and p[-1] not in owner._sources)
            if not counts:continue
            blocked=any(s!='unobserved' for _,_,s in x.unresolved)
            for sid,n in counts.items():
                a=stats.setdefault(sid,[0,0.,0,0]);a[0]+=int(len(counts)==1 and not blocked);a[1]+=(0. if blocked else 1./len(counts));a[2]+=n;a[3]+=1
        ranked=tuple(sorted((SourceRequest(s,*v) for s,v in stats.items()),key=lambda x:(-x.immediate_query_gain,-x.weighted_progress,-x.blocked_paths,-x.queries,x.subject)))
        return DiscoveryPlan(expected_pin,queries,ranked)
def verify_plan(owner,plan,*,expected_pin):
    return type(plan)is DiscoveryPlan and not plan.execution_permitted and plan.owner_pin==expected_pin and plan_missing_sources(owner,plan.requests,expected_pin=expected_pin)==plan
