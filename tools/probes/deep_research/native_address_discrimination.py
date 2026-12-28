"""Read-only native address score diagnosis, no selected token or answer."""
import math
import torch

def centered_query_scores(query,stored):
    """Mean-center using only resident observed sensory keys, no labels."""
    if type(stored) is not dict or len(stored)<2 or any(type(k) is not int or k<0 for k in stored):
        raise ValueError("bounded resident index required")
    if len(stored)>1024:raise ValueError("resident key budget")
    ids=sorted(stored)
    keys=torch.stack([stored[i].detach().cpu().double().flatten() for i in ids])
    q=query.detach().cpu().double().flatten()
    if keys.shape[1:]!=q.shape or not bool(torch.isfinite(keys).all() and torch.isfinite(q).all()):
        raise ValueError("invalid sensory key")
    if float(q.norm())<=1e-12 or bool((keys.norm(dim=1)<=1e-12).any()):raise ValueError("zero sensory key")
    # Normalize before centering to factor out magnitude drift.
    keys=torch.nn.functional.normalize(keys,dim=1);q=torch.nn.functional.normalize(q,dim=0)
    mean=keys.mean(dim=0)
    kc=keys-mean;qc=q-mean
    raw=keys@q
    if float(qc.norm())<=1e-12 or bool((kc.norm(dim=1)<=1e-12).any()):
        centered=None
    else:centered=torch.nn.functional.normalize(kc,dim=1)@torch.nn.functional.normalize(qc,dim=0)
    return dict(raw={i:float(v) for i,v in zip(ids,raw,strict=True)},
                centered=None if centered is None else {i:float(v) for i,v in zip(ids,centered,strict=True)},
                release_permitted=False)

def rank_diagnostic(scores,target,*,tie_tol=1e-9):
    # Target enters only this standalone *post hoc* evaluator.
    if scores is None:return None
    if not scores or any(type(k) is not int or not math.isfinite(v) for k,v in scores.items()):raise ValueError("invalid ranking")
    ranked=sorted(scores.items(),key=lambda x:(-x[1],x[0]));top=ranked[0][1]
    supported=[e for e,v in ranked if abs(v-top)<=tie_tol]
    if target not in scores:return dict(retrieved=False,unique_top1=False,top_ties=len(supported),rank=None,worst_rank=None)
    score=scores[target]
    return dict(retrieved=True,unique_top1=supported==[target],top_ties=len(supported),
        rank=1+sum(v>score+tie_tol for v in scores.values()),
        worst_rank=sum(v>=score-tie_tol for v in scores.values()))
