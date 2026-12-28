"""One-candidate bounded online native historical gradient coreset.

This greedily approximates the current retained union plus one actual new
event, not the unobserved/unretained full past. No shadow historical bank.
"""
import torch
from .cam_gradient_coreset import gradient_gram
from ziwago.organism.trainer_handoff import data_sha256

def choose_victim(K,ticks):
    if (type(K) is not torch.Tensor or K.dtype!=torch.float64 or K.ndim!=2 or K.shape[0]!=K.shape[1]
        or not 2<=len(K)<=65 or not bool(torch.isfinite(K).all()) or not torch.allclose(K,K.T,rtol=0.,atol=1e-10)
        or type(ticks) is not tuple or len(ticks)!=len(K) or len(ticks)!=len(set(ticks)) or any(type(t) is not int for t in ticks)):
        raise ValueError("Exact bounded online union Gram victim")
    n=len(K)
    # Retain n-1 events to match their scaled full-union gradient.
    # Mask with 1/n for every item except victim's 1/n−1.
    costs=K.sum()/(n*n)-2*K.sum(dim=1)/n+K.diag()
    victim=min(range(n),key=lambda i:(float(costs[i]),ticks[i]))
    return victim,tuple(float(v) for v in costs)

def actual_online_victim(loop,bank,entry):
    candidates=list(bank)+[entry]
    X=torch.stack([r["feature"] for r in candidates])
    cols=torch.tensor([loop.token_to_col[r["target"]] for r in candidates],dtype=torch.long)
    K,_,_=gradient_gram(X,loop.w_projector,cols)
    ticks=tuple(r["tick_ids"][-1] for r in candidates)
    victim,costs=choose_victim(K,ticks)
    return victim,dict(candidate_slots=[r["retention_slot"] for r in candidates],candidate_ticks=ticks,gram_sha256=data_sha256(K),
        gram_bytes=K.numel()*8,union_objectives=costs,victim_slot=candidates[victim]["retention_slot"],selected_objective=costs[victim],
        hypothetical_full_gradient_bytes=len(candidates)*loop.w_projector.numel()*4)
