"""Research-only source-only budgeted anchor selection under predicted drift."""
from __future__ import annotations
import torch
@torch.no_grad()
def select_anchors(rows,labels,delta,*,per_label=2,rank_aware=True):
    """Fixed label-group budgets and deterministic row IDs.

    Predicted damage is ||r_i Delta||_2; rank-aware score multiplies by
    normalized residual norm after projection onto previously selected rows.
    Inputs must be actual training-source rows and unconstrained candidate
    update; no reserve labels or model test outcome.
    """
    if (rows.ndim!=2 or labels.shape!=(len(rows),) or delta.ndim!=2 or delta.shape[0]!=rows.shape[1] or type(per_label) is not int or per_label<1 or rows.device.type!="cpu" or delta.device.type!="cpu" or not bool(torch.isfinite(rows).all() and torch.isfinite(delta).all())):raise ValueError("invalid source anchor budget")
    x=rows.double();d=(x@delta.double()).norm(dim=1);norm=x.norm(dim=1)
    if not bool((norm>0).all()):raise ValueError("empty source anchor row")
    selected=[];basis=[]
    for step in range(per_label):
        for label in sorted(set(labels.tolist())):
            available=[int(i) for i in (labels==label).nonzero().flatten() if int(i) not in selected]
            if not available:continue
            opts=[]
            for i in available:
                q=x[i].clone()
                for b in basis:q-=torch.dot(q,b)*b
                score=float(d[i])*(float(q.norm()/norm[i]) if rank_aware else 1.)
                opts.append((score,float(d[i]),i,q))
            _,_,i,q=max(opts,key=lambda z:(z[0],z[1],-z[2]));selected.append(i)
            if float(q.norm())>1e-10:basis.append(q/q.norm())
    return torch.tensor(selected,dtype=torch.int64)

@torch.no_grad()
def folded_source_drift(reference,candidate,groups):
    """Exact ideal FP64 full-vocabulary score-change norm without dense W.

    groups are old actual source teacher feature tensors in caller's fixed order.
    Duplicate common absent column contributes its multiplicity to squared norm.
    No current retained native forward is executed for selection.
    """
    if reference.vocab!=candidate.vocab or reference.common.shape!=candidate.common.shape:raise ValueError("foreign folded source coordinates")
    support=sorted(set(reference.support.tolist())|set(candidate.support.tolist()));v=len(reference.vocab)
    def columns(proj):
        z=proj.common.double()[:,None].expand(-1,len(support)+1).clone()
        loc={key:j for j,key in enumerate(support)}
        for j,key in enumerate(proj.support.tolist()):z[:,loc[key]]=proj.values[:,j].double()
        return z
    delta=columns(candidate)-columns(reference);out=[]
    for x in groups:
        if x.ndim!=2 or x.shape[1]!=delta.shape[0] or not len(x) or x.device.type!="cpu" or not bool(torch.isfinite(x).all()):raise ValueError("invalid original source rows")
        s=x.double()@delta;loss=s[:,:len(support)].square().sum()+max(0,v-len(support))*s[:,-1].square().sum()
        out.append(float(loss.sqrt()))
    return out
