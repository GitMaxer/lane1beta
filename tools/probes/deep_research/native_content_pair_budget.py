"""Bound a teacher-only target/strongest-content-rival proposal by stock SGD budget."""
from __future__ import annotations
import math
import torch

@torch.no_grad()
def pair_proposal(read,scores,error,gain,target,eos,*,margin=.1):
    if (read.ndim!=1 or scores.ndim!=1 or error.shape!=scores.shape or len(scores)<3
        or not 0<=target<len(scores) or not 0<=eos<len(scores) or not 0<gain<=2.5
        or not 0<=margin<=1 or not bool(torch.isfinite(read).all() and torch.isfinite(scores).all() and torch.isfinite(error).all())):
        raise ValueError('invalid native paired-content geometry')
    x=read.double();norm=float(x.norm());e=error.detach().double().clone();e[eos]=0
    budget=float(gain)*norm*float(e.norm());
    if norm<=1e-12:raise ValueError('zero physical read')
    if target==eos:return {},dict(target=target,rival=None,stock_content_budget=budget,requested_content_norm=0.,gap_before=None,requested_pair_margin_gain=0.)
    s=scores.detach().double().clone();s[target]=s[eos]=-torch.inf;rival=int(s.argmax());gap=float(scores[target])-float(scores[rival]);a=min(budget/math.sqrt(2.),max(0.,margin-gap)/(2*norm));direction=x/norm;d=a*direction
    return ({target:d,rival:-d} if a else {}),dict(target=target,rival=rival,stock_content_budget=budget,requested_content_norm=math.sqrt(2.)*a,gap_before=gap,requested_pair_margin_gain=2*a*norm)
