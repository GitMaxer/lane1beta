"""Research-only source-observed negative teacher overlap weighting.

A near-identical observed content/negative feature cannot safely be assumed
separable. Weight is a bounded heuristic, not a correctness or abstention proof.
No holdout labels or target tokens enter query or source geometry.
"""
import math
import torch

def negative_weights(content,negative,*,cutoff=.9,floor=.1):
    if (content.ndim!=2 or negative.ndim!=2 or content.shape[1]!=negative.shape[1] or not len(content) or not len(negative)
        or content.device.type!="cpu" or negative.device.type!="cpu" or not bool(torch.isfinite(content).all() and torch.isfinite(negative).all())
        or not bool((content.norm(dim=1)>0).all() and (negative.norm(dim=1)>0).all())
        or not math.isfinite(cutoff) or not 0<=cutoff<1 or not math.isfinite(floor) or not 0<floor<=1):
        raise ValueError("invalid observed source rows")
    a=torch.nn.functional.normalize(content.double(),dim=1);b=torch.nn.functional.normalize(negative.double(),dim=1)
    near=(b@a.T).max(1).values.clamp(-1,1)
    w=(1-(near-cutoff).clamp(min=0)/(1-cutoff)*(1-floor)).clamp(floor,1.)
    return w,dict(max_cosine=near.tolist(),weights=w.tolist(),cutoff=cutoff,floor=floor,execution_permitted=False)
