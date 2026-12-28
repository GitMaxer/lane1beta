"""Research-only selective agreement on matched actual clock identity receipts."""
from __future__ import annotations
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class Policy:
    mode:str
    floor:float
    gap:float
    def __post_init__(self):
        if self.mode not in ("cusum","overlap","novel_overlap","unanimous_nonempty","consensus2") or not all(math.isfinite(x) and 0<=x<=1.1 for x in (self.floor,self.gap)):raise ValueError("invalid bounded clock policy")
    def select(self,rows):
        candidates=[]
        selected=rows if self.mode in ("unanimous_nonempty","consensus2") else {self.mode:rows[self.mode]}
        for r in selected.values():
            rank=r["top5"]
            if r["available_anchors"]!=3 or not rank or rank[0][1]<self.floor or rank[0][1]-(rank[1][1] if len(rank)>1 else 0.)<self.gap:continue
            candidates.append(rank[0][0])
        if not candidates or len(set(candidates))!=1 or self.mode=="consensus2" and len(candidates)<2:return None
        return candidates[0]
def matched(rows):
    by={}
    for r in rows:
        key=(r["modality"],r["seed"],r["index"],r["kind"]);d=by.setdefault(key,{})
        if r["clock"] in d:raise ValueError("duplicate actual view")
        d[r["clock"]]=r
    if any(set(d)!={"cusum","overlap","novel_overlap"} or len({r["target"] for r in d.values()})!=1 for d in by.values()):raise ValueError("incomplete matched clock evidence")
    return tuple(d for _,d in sorted(by.items()))
def evaluate(policy,rows):
    correct=wrong=false=0;by={}
    for d in rows:
        r=d["cusum"];target=r["target"];a=policy.select(d);k=by.setdefault(f'{r["modality"]}:{r["kind"]}',dict(stored=0,novel=0,correct=0,wrong=0,novel_false=0))
        if target is None:
            k["novel"]+=1
            if a is not None:false+=1;k["novel_false"]+=1
        else:
            k["stored"]+=1
            if a==target:correct+=1;k["correct"]+=1
            elif a is not None:wrong+=1;k["wrong"]+=1
    return dict(correct=correct,wrong=wrong,novel_false=false,n=len(rows),by_kind=by)
def fit(rows):
    if not rows:raise ValueError("actual calibration required")
    grid=[]
    for mode in ("cusum","overlap","novel_overlap","unanimous_nonempty","consensus2"):
        for floor in (.3,.35,.4,.45,.5,.55,.6,.7,.8,.9,1.1):
            for gap in (.05,.075,.1,.125,.15,.2,.3,.4):
                p=Policy(mode,floor,gap);r=evaluate(p,rows);grid.append((p,r))
    feasible=[(p,r) for p,r in grid if not r["wrong"] and not r["novel_false"]]
    return max(feasible,key=lambda z:(z[1]["correct"],z[0].floor,z[0].gap,z[0].mode)),len(grid)
