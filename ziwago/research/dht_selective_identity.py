"""Experimental fixed-grid selective identity calibration, not a live permit.

Calibration and test populations must be disjoint; multiple perturbations
of the same source are kept in one risk unit. No exchangeability or
distribution-free guarantee is claimed for correlated native owners.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
MODES=("full","native_agreement","group_agreement","both_agreement")

@dataclass(frozen=True)
class Policy:
    mode:str
    floor:float
    margin:float
    def __post_init__(self):
        if self.mode not in MODES or not all(math.isfinite(x) and x>=0 for x in (self.floor,self.margin)):
            raise ValueError("invalid bounded selective policy")
    def select(self,observation):
        f=observation["full_multimodal"]
        if not f["top5"]:return None
        a=f["top5"][0];s=f["scores"];gap=s[0]-(s[1] if len(s)>1 else 0.)
        if s[0]<self.floor or gap<=0 or gap<self.margin:return None
        if self.mode in ("native_agreement","both_agreement") and observation["native_lsh"]["top5"][:1]!=[a]:return None
        if self.mode in ("group_agreement","both_agreement") and observation["exact_ca3_group_full"]["top5"][:1]!=[a]:return None
        return a

def observations(rows):
    out={}
    for r in rows:
        key=(r["seed"],r["index"],r["kind"])
        v=out.setdefault(key,{})
        if r["arm"] in v:raise ValueError("duplicate observation arm")
        if len(r["top5"])!=len(r["scores"]) or any(not math.isfinite(s) for s in r["scores"]):raise ValueError("invalid ranking receipt")
        v[r["arm"]]=r
    for v in out.values():
        if set(v)!={"ca3_only","native_lsh","full_multimodal","exact_ca3_group_full"} or len({r["target"] for r in v.values()})!=1:raise ValueError("unmatched query arms")
    return out

def evaluate(policy,obs):
    correct=wrong=novel_false=0;bad_stored=set();bad_novel=set();stored_set=set();novel_set=set();stored_n=novel_n=0
    by_kind={}
    for (seed,index,kind),r in obs.items():
        ref=r["full_multimodal"];t=ref["target"];a=policy.select(r);key=(seed,index)
        k=by_kind.setdefault(kind,dict(stored_n=0,novel_n=0,correct=0,wrong=0,novel_false=0))
        if t is None:
            novel_set.add(key);novel_n+=1;k["novel_n"]+=1
            if a is not None:novel_false+=1;bad_novel.add(key);k["novel_false"]+=1
        else:
            stored_set.add(key);stored_n+=1;k["stored_n"]+=1
            if a==t:correct+=1;k["correct"]+=1
            elif a is not None:wrong+=1;bad_stored.add(key);k["wrong"]+=1
    return dict(correct=correct,wrong=wrong,novel_false=novel_false,stored_views=stored_n,novel_views=novel_n,
                bad_stored_samples=len(bad_stored),bad_novel_samples=len(bad_novel),stored_samples=len(stored_set),novel_samples=len(novel_set),by_kind=by_kind)

def fit(calibration):
    if not calibration:raise ValueError("calibration observations required")
    grid=[]
    for mode in MODES:
        for floor in (.3,.4,.5,.6,.7,.8,.9,1.,1.1):
            for margin in (0.,.01,.025,.05,.1,.2):
                p=Policy(mode,floor,margin);r=evaluate(p,calibration)
                grid.append((p,r))
    feasible=[(p,r) for p,r in grid if not r["bad_stored_samples"] and not r["bad_novel_samples"]]
    # Explicit reject-all policy exists at full-score floor1.1
    # for bounded native salience .5; no promise of positive coverage.
    if not feasible:raise ValueError("no calibratable safe policy")
    return max(feasible,key=lambda x:(x[1]["correct"],x[0].floor,x[0].margin,x[0].mode)),grid
