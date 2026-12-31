"""M113 constrained local inverse-physics credit.

A first-tick dendritic voltage is measured from an independent physical
teacher. Invert this local model (not a speech/logit/mesh decoder) to
estimate raw branch drive; regress new drive residual only in old
chart-null subspaces with bounded weights and a Cauchy certificate.
Select damping/ridge by measured TRAIN branch voltage, never held.
"""
import math
import torch
from .branch_local_credit import measured_voltage

def inverse_voltage(tree,target):
    y=(target.double()+70.)/(60.*(-math.expm1(-.1)))
    if tree.enable_deep_7level and tree.k>=5:
        v=torch.linalg.solve(tree.w_branch_cascade.double(),y.T).T
        if not bool(torch.isfinite(v).all()) or float(v.abs().max())>1.00001:raise ValueError('incompatible physical voltage receipt')
        clipped=int(torch.count_nonzero(v.abs()>1.-1e-6));return torch.atanh(v.clamp(-1.+1e-6,1.-1e-6)),clipped
    return y,0

@torch.no_grad()
def fit_protected_branch(tree,xs,targets,guard,*,expected_source,max_error=2e-6):
    if expected_source!=guard.source_pin or not torch.equal(tree.mask,guard.mask):raise ValueError('stale or changed branch guard')
    if not xs or len(xs)!=len(targets) or any(x.shape!=(1,tree.d) for x in xs) or any(t.shape!=(1,tree.k) for t in targets):raise ValueError('finite source-local paired voltage')
    x=torch.cat(xs).double();y=torch.cat(targets).double()
    if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()) or not math.isfinite(max_error) or max_error<=0:raise ValueError('finite pairs/budget')
    desired,clipped=inverse_voltage(tree,y);before=tree.w_syn.clone()
    affinity=(torch.arange(tree.k,device=tree.mask.device)[:,None]==tree.mask[None,:]).double()
    residual=desired-x@(before.double()*affinity).T
    def objective():
        vals=[float((measured_voltage(tree,q)-t).square().mean()) for q,t in zip(xs,targets)]
        return sum(vals)/len(vals)
    baseline=objective();best=(baseline,0.,0.,before.clone());evals=len(xs);candidates=0;refused=0
    try:
        # Fixed, finite train-only grid.
        for ridge in (.001,.01,.1,1.):
            direction=torch.zeros_like(before,dtype=torch.float64)
            for k,(ix,w0,q,xmax,rmax) in enumerate(guard.parts):
                a=x[:,ix];a=a-(a@q.T)@q
                if not a.numel():continue
                coef=torch.linalg.solve(a@a.T+ridge*torch.eye(len(x),dtype=a.dtype,device=a.device),residual[:,k])
                d=a.T@coef
                d=d-q.T@(q@d)
                direction[k,ix]=d
            for scale in (1.,.5,.25,.125):
                cand=(before.double()+scale*direction).to(before.dtype)
                if not bool(torch.isfinite(cand).all()) or not bool((cand.abs()<=3.).all()) or any(guard._bound(k,cand[k,ix])>max_error for k,(ix,*_) in enumerate(guard.parts)):
                    refused+=1;continue
                tree.w_syn=cand;score=objective();evals+=len(xs);candidates+=1
                if score<best[0]:best=(score,ridge,scale,cand.clone())
        tree.w_syn=best[3]
    except BaseException:
        tree.w_syn=before
        raise
    assert torch.equal(tree.w_syn[:,:64],before[:,:64]) and guard.bound(tree)<=max_error
    return dict(train_voltage_before=baseline,train_voltage_after=best[0],ridge=best[1],scale=best[2],clipped_targets=clipped,local_evals=evals,candidates=candidates,refused=refused,certificate=guard.bound(tree),weight_writes=int(torch.count_nonzero(tree.w_syn!=before)))
