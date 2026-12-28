"""Research-only selective proposal from actual positive current native comparisons.

No candidate ID injected, no native score changed, no release permission.
"""
from __future__ import annotations
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class VotePolicy:
    query_min:float
    ca3_min:float
    strength_min:float
    margin:float
    def select(self,row):
        if any(not math.isfinite(x) or x<0 for x in (self.query_min,self.ca3_min,self.strength_min,self.margin)):
            raise ValueError("invalid bounded vote policy")
        cand=[]
        for c in row["comparisons"]:
            if c["status"]!="positive" or c["prefix_mismatch_count"]!=0 or not c["current_owner"]:continue
            if (c["query_match"]>=self.query_min and c["ca3_match"]>=self.ca3_min and c["strength"]>=self.strength_min):
                cand.append(c)
        cand.sort(key=lambda c:(-c["strength"],c["dht_episode_id"]))
        if not cand:return None
        if len(cand)>1 and (cand[0]["strength"]-cand[1]["strength"]<=0 or cand[0]["strength"]-cand[1]["strength"]<self.margin):return None
        return cand[0]["dht_episode_id"]

def evaluate(policy,rows):
    correct=wrong=novel_false=0;by={}
    for r in rows:
        t=r["target_episode"];a=policy.select(r);k=by.setdefault(r["kind"],dict(n=0,correct=0,wrong=0,novel_false=0));k["n"]+=1
        if a is None:continue
        if t is None:novel_false+=1;k["novel_false"]+=1
        elif a==t:correct+=1;k["correct"]+=1
        else:wrong+=1;k["wrong"]+=1
    return dict(correct=correct,wrong=wrong,novel_false=novel_false,n=len(rows),by_kind=by)

def fit(rows):
    if not rows:raise ValueError("actual calibration required")
    grid=[]
    for q in (0.,.2,.4,.6,.8,.9,1.1):
        for c in (0.,.2,.5,.8):
            for floor in (0.,.05,.1,.2):
                for margin in (0.,.01,.025,.05):
                    p=VotePolicy(q,c,floor,margin);r=evaluate(p,rows);grid.append((p,r))
    feasible=[(p,r) for p,r in grid if not r["wrong"] and not r["novel_false"]]
    if not feasible:raise ValueError("no conservative candidate")
    return max(feasible,key=lambda z:(z[1]["correct"],z[0].query_min,z[0].ca3_min,z[0].strength_min,z[0].margin)),len(grid)
