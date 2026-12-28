"""Research-only frozen selective gate on actual raw/fast native-address receipts."""
from __future__ import annotations
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class Policy:
    agreement:str
    floor:float
    gap:float
    def __post_init__(self):
        if self.agreement not in ("soft2","strict","raw_soft","all") or not all(math.isfinite(x) and 0<=x<=1.1 for x in (self.floor,self.gap)):raise ValueError("invalid policy")
    def select(self,fast,raw):
        if fast["refused"] or not fast.get("soft4_top5"):return None
        rank=fast["soft4_top5"];scores=fast["soft4_scores"]
        if not scores or not all(math.isfinite(x) for x in scores):return None
        if scores[0]<self.floor or scores[0]-(scores[1] if len(scores)>1 else 0.)<self.gap:return None
        ep=rank[0]
        if fast.get("soft2_top5",[])[:1]!=[ep]:return None
        if self.agreement in ("strict","all") and (fast.get("top5",[])[:1]!=[ep] or fast.get("native_top5",[])[:1]!=[ep]):return None
        if self.agreement in ("raw_soft","all") and (raw["refused"] or raw.get("soft4_top5",[])[:1]!=[ep]):return None
        return ep
def paired(rows):
    by={}
    for r in rows:
        key=(r["seed"],r["index"],r["kind"])
        arm=r["arm"];d=by.setdefault(key,{})
        if arm in d:raise ValueError("duplicate actual view")
        d[arm]=r
    if any(set(d)!={"raw","channel_fast"} or d["raw"]["target"]!=d["channel_fast"]["target"] for d in by.values()):raise ValueError("missing matched actual view")
    return tuple((d["channel_fast"],d["raw"]) for _,d in sorted(by.items()))
def evaluate(policy,rows):
    correct=wrong=novel=0;by={}
    for f,r in rows:
        k=by.setdefault(f["kind"],dict(stored=0,novel=0,correct=0,wrong=0,novel_false=0))
        t=f["target"];a=policy.select(f,r)
        if t is None:
            k["novel"]+=1
            if a is not None:novel+=1;k["novel_false"]+=1
        else:
            k["stored"]+=1
            if a==t:correct+=1;k["correct"]+=1
            elif a is not None:wrong+=1;k["wrong"]+=1
    return dict(correct=correct,wrong=wrong,novel_false=novel,n=len(rows),by_kind=by)
def fit(rows):
    if not rows:raise ValueError("actual calibration required")
    grid=[]
    for mode in ("soft2","strict","raw_soft","all"):
        for floor in (.2,.25,.3,.35,.4,.45,.5,.55,.6,.7,.8,.9,1.1):
            for gap in (.025,.05,.075,.1,.125,.15,.2,.3,.4):
                p=Policy(mode,floor,gap);r=evaluate(p,rows);grid.append((p,r))
    feasible=[(p,r) for p,r in grid if not r["wrong"] and not r["novel_false"]]
    return max(feasible,key=lambda z:(z[1]["correct"],z[0].floor,z[0].gap,z[0].agreement)),len(grid)
