"""Research-only frozen earliest-prefix selective decision."""
from __future__ import annotations
import torch

def observation(score,tick):
    if score.ndim!=1 or len(score)<2 or not torch.isfinite(score).all() or tick<1:raise ValueError("invalid causal readout")
    v,i=torch.topk(score,2);return dict(tick=int(tick),winner=int(i[0]),margin=float(v[0]-v[1]))
def decide(obs,margin,agreement=2):
    if not 0<=margin<=1e9 or agreement<1:raise ValueError("invalid frozen policy")
    run=0;last=None
    for o in obs:
        run=run+1 if o["winner"]==last else 1;last=o["winner"]
        if run>=agreement and o["margin"]>=margin:return dict(selected=last,tick=o["tick"])
    return dict(selected=None,tick=obs[-1]["tick"])
def fit_policy(rows):
    if not rows:raise ValueError("missing training validation")
    grid=[]
    for margin in (0.,.01,.025,.05,.075,.1,.15,.2,.3,1e9):
        for agreement in (1,2):
            ds=[decide(r["obs"],margin,agreement) for r in rows];correct=sum(d["selected"]==r["label"] for d,r in zip(ds,rows));wrong=sum(d["selected"] is not None and d["selected"]!=r["label"] for d,r in zip(ds,rows));n=correct+wrong
            if (n>=4 and correct/n>=.9) or n==0:grid.append(dict(margin=margin,agreement=agreement,correct=correct,wrong=wrong,ticks=sum(d["tick"] for d in ds)))
    return max(grid,key=lambda r:(r["correct"],-r["wrong"],-r["ticks"],r["margin"],r["agreement"]))
