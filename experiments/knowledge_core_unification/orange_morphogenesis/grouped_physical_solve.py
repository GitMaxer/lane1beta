"""M114 participant-disjoint local inverse-physics selection.

Choose damping/ridge by leave-one-TRAIN-source-group-out physical
voltage, not by held results and not by fitting its own target. Final
refit on the same admitted TRAIN B, retain old span certificate.
"""
import math
import torch
from .branch_local_credit import measured_voltage
from .protected_branch_solve import inverse_voltage

@torch.no_grad()
def fit_grouped_branch(tree,xs,targets,groups,guard,*,expected_source,max_error=2e-6):
    if expected_source!=guard.source_pin or not torch.equal(tree.mask,guard.mask):raise ValueError('stale or changed branch guard')
    if not xs or len(xs)!=len(targets) or len(xs)!=len(groups) or any(x.shape!=(1,tree.d) for x in xs) or any(t.shape!=(1,tree.k) for t in targets):raise ValueError('paired source groups')
    if len(set(groups))<2:raise ValueError('independent source groups required')
    if not math.isfinite(max_error) or max_error<=0:raise ValueError('finite positive budget')
    x=torch.cat(xs).double();y=torch.cat(targets).double()
    if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):raise ValueError('finite source pairs')
    desired,clipped=inverse_voltage(tree,y);before=tree.w_syn.clone()
    affinity=(torch.arange(tree.k,device=tree.mask.device)[:,None]==tree.mask[None,:]).double()
    residual=desired-x@(before.double()*affinity).T
    grid=[(0.,0.)]+[(r,s) for r in (.001,.01,.1,1.) for s in (1.,.5,.25,.125)]
    folds=[([i for i,g in enumerate(groups) if g!=z],[i for i,g in enumerate(groups) if g==z]) for z in dict.fromkeys(groups)]
    scores={g:[] for g in grid};invalid={g:0 for g in grid};evals=0
    def direction(ids,ridge):
        d=torch.zeros_like(before,dtype=torch.float64)
        for k,(ix,w0,q,xmax,rmax) in enumerate(guard.parts):
            a=x[ids][:,ix];a=a-(a@q.T)@q
            if not a.numel():continue
            u=a.T@torch.linalg.solve(a@a.T+ridge*torch.eye(len(ids),dtype=a.dtype,device=a.device),residual[ids,k])
            d[k,ix]=u-q.T@(q@u)
        return d
    def valid(cand):
        return bool(torch.isfinite(cand).all()) and bool((cand.abs()<=3.).all()) and all(guard._bound(k,cand[k,ix])<=max_error for k,(ix,*_) in enumerate(guard.parts))
    def score(cand,ids):
        nonlocal evals
        tree.w_syn=cand
        out=[float((measured_voltage(tree,xs[i])-targets[i]).square().mean()) for i in ids];evals+=len(out)
        return out
    try:
        for fit,cal in folds:
            scores[(0.,0.)]+=score(before,cal)
            for ridge in (.001,.01,.1,1.):
                d=direction(fit,ridge)
                for scale in (1.,.5,.25,.125):
                    cand=(before.double()+scale*d).to(before.dtype);key=(ridge,scale)
                    if not valid(cand):invalid[key]+=1;continue
                    scores[key]+=score(cand,cal)
        eligible=[(sum(scores[key])/len(xs),key) for key in grid if len(scores[key])==len(xs)]
        cal_score,key=min(eligible,key=lambda a:(a[0],grid.index(a[1])))
        baseline=sum(score(before,list(range(len(xs)))))/len(xs)
        final=before;chosen=key
        if key!=(0.,0.):
            ridge,scale=key;d=direction(list(range(len(xs))),ridge)
            for f in (1.,.5,.25,.125):
                cand=(before.double()+scale*f*d).to(before.dtype)
                if valid(cand):final=cand;chosen=(ridge,scale*f);break
        train_score=sum(score(final,list(range(len(xs)))))/len(xs)
        if train_score>baseline:final=before;chosen=(0.,0.);train_score=baseline
        tree.w_syn=final
    except BaseException:tree.w_syn=before;raise
    assert torch.equal(tree.w_syn[:,:64],before[:,:64]) and guard.bound(tree)<=max_error
    return dict(train_voltage_before=baseline,train_voltage_after=train_score,cal_selected=list(key),ridge=chosen[0],scale=chosen[1],cal_voltage=cal_score,cal_baseline=sum(scores[(0.,0.)])/len(xs),folds=len(folds),clipped_targets=clipped,local_evals=evals,certificate=guard.bound(tree),weight_writes=int(torch.count_nonzero(tree.w_syn!=before)))
