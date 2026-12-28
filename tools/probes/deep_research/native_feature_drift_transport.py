"""Read-only paired physical feature drift and leave-one-prompt-out transport.

No targets or output scores enter the fit. Does not change a model, prove
counterfactual physical behavior, or constitute a heldout free-generation test.
"""
from __future__ import annotations
import torch

def _metrics(pred,target):
    delta=pred-target
    return dict(mean_l2=float(delta.norm(dim=1).mean()),max_l2=float(delta.norm(dim=1).max()),
                mean_cos=float(torch.nn.functional.cosine_similarity(pred,target,dim=1).mean()))

@torch.no_grad()
def drift_transport_audit(pre,post,groups,*,ridge=.1):
    if (pre.shape!=post.shape or pre.ndim!=2 or len(pre)!=len(groups) or len(pre)<3 or len(pre)>256
        or len(set(groups))<2 or type(ridge) not in (int,float) or not 0<ridge<=1
        or not bool(torch.isfinite(pre).all() and torch.isfinite(post).all())):
        raise ValueError("bounded matched physical feature pairs required")
    a=pre.double();b=post.double();preds=[];truth=[];raw=[];folds=[]
    # Minimum perturbation on observed row span: T=I+B^T(BB^T+lambda I)^-1(A-B)
    # Evaluate leave-one-prompt-out, not same-row interpolation.
    for group in sorted(set(groups)):
        train=torch.tensor([g!=group for g in groups]);test=~train
        x,y=b[train],a[train];z=b[test]
        alpha=torch.linalg.solve(x@x.T+ridge*torch.eye(len(x),dtype=x.dtype),y-x)
        pred=z+(z@x.T)@alpha
        preds.append(pred);truth.append(a[test]);raw.append(z)
        folds.append(dict(group=group,count=int(test.sum()),baseline=_metrics(z,a[test]),transport=_metrics(pred,a[test])))
    raw=torch.cat(raw);pred=torch.cat(preds);truth=torch.cat(truth)
    return dict(pairs=len(a),dimensions=a.shape[1],exact_pairs=sum(torch.equal(x,y) for x,y in zip(a,b,strict=True)),
                baseline=_metrics(raw,truth),ridge_transport=_metrics(pred,truth),folds=folds,
                training_only_pairs=True,heldout_prompt_fold_only=True,actual_native_counterfactual=False,release_permitted=False)
