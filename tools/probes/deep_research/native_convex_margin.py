"""Certified max uniform full-vocabulary margin on observed physical features.

The apparent per-column sphere constraint becomes a convex ball in the row
span whenever the orthogonal complement is nonempty. Complete the unused
norm in the orthogonal complement without changing any observed raw score.
Primal margin is measured on the restored float32 W; an independently
computed global dual upper bound uses nonnegative normalized multipliers.
No held-out rows, output routing, EOS masks or changes to unsupported W.
"""
from __future__ import annotations
import numpy as np
import torch
from scipy.optimize import minimize
from .native_balanced_margin import _validate,_fixed_max,_margins

@torch.no_grad()
def convex_margin_sphere_fit(anchor,x,labels,ids,*,eos,max_iter=150,block=1024):
    if type(max_iter) is not int or not 1<=max_iter<=300:raise ValueError("solver budget")
    xx,cols,gold,stop,active=_validate(anchor,x,labels,ids,eos)
    n,d=xx.shape;k=len(active)
    if n>256 or k>64:raise ValueError("convex probe budget")
    _,s,vh=torch.linalg.svd(xx,full_matrices=False)
    rank=int((s>max(xx.shape)*torch.finfo(xx.dtype).eps*s.max()).sum())
    if not 0<rank<d or rank*k>4096:raise ValueError("row space requires nonempty complement and bounded optimization")
    basis=vh[:rank].T.contiguous()
    z=(xx@basis).numpy();orig=anchor[:,cols].double();r=orig.norm(dim=0).numpy()
    if not np.all(r>0):raise ValueError("zero supported source radius")
    absent=torch.ones(len(ids),dtype=torch.bool);absent[cols]=False
    fixed=_fixed_max(anchor,xx,absent,block).numpy()
    A=[];c=[];meta=[]
    for i,y in enumerate(gold.tolist()):
        for j in range(k):
            if j==y:continue
            u=np.zeros((k,rank));u[y]=z[i];u[j]=-z[i]
            A.append(u.reshape(-1));c.append(0.);meta.append((i,y,j))
        if np.isfinite(fixed[i]):
            u=np.zeros((k,rank));u[y]=z[i]
            A.append(u.reshape(-1));c.append(float(fixed[i]));meta.append((i,y,-1))
    A=np.asarray(A);c=np.asarray(c);v0=(orig.T@basis).numpy().reshape(-1)
    g0=float(np.min(A@v0-c))
    a1=np.column_stack((A,-np.ones(len(A))))
    def linear(v):return a1@v-c
    def ball(v):return r*r-np.square(v[:-1].reshape(k,rank)).sum(axis=1)
    def balljac(v):
        jac=np.zeros((k,k*rank+1))
        for j in range(k):jac[j,j*rank:(j+1)*rank]=-2*v[j*rank:(j+1)*rank]
        return jac
    grad=np.zeros(k*rank+1);grad[-1]=-1
    result=minimize(lambda v:-v[-1],np.r_[v0,g0],jac=lambda v:grad,method="SLSQP",
          constraints=[dict(type="ineq",fun=linear,jac=lambda v:a1),dict(type="ineq",fun=ball,jac=balljac)],
          options=dict(maxiter=max_iter,ftol=1e-10,disp=False))
    if not np.isfinite(result.x).all():raise RuntimeError("nonfinite solver result")
    # Any finite proposal can be projected into the norm balls. The lower
    # bound is measured after exact-residual completion and dtype conversion.
    u=torch.from_numpy(result.x[:-1].reshape(k,rank)).T
    radii=torch.from_numpy(r)
    un=u.norm(dim=0)
    u=u*torch.minimum(torch.ones_like(un),radii/un.clamp_min(1e-300))
    inspan=basis@u;residual=orig-basis@(basis.T@orig)
    residual=residual-basis@(basis.T@residual)
    for j in range(k):
        if float(residual[:,j].norm())<1e-10:
            diag=1-basis.square().sum(dim=1);idx=int(diag.argmax())
            e=torch.zeros(d,dtype=torch.float64);e[idx]=1
            residual[:,j]=e-basis@(basis.T@e)
    direction=residual/residual.norm(dim=0)
    needed=(radii.square()-inspan.square().sum(dim=0)).clamp_min(0).sqrt()
    completed=inspan+direction*needed
    candidate=anchor.clone();candidate[:,cols]=completed.to(anchor)
    norm_error=float((candidate[:,cols].double().norm(dim=0)-radii).abs().max())
    if norm_error>2e-6 or not bool(torch.equal(candidate[:,absent],anchor[:,absent])):
        raise RuntimeError("source sphere or unsupported columns changed")
    lower=float(_margins(xx@candidate[:,cols].double(),gold,torch.from_numpy(fixed)).min())
    # Any alpha in the probability simplex yields a valid dual upper bound
    # on the sphere as well as the ball. Compute in the original full space,
    # not the truncated basis, to avoid a numerical rank assumption in bound.
    mul=getattr(result,"multipliers",None)
    alpha=np.maximum(0.,np.asarray(mul[:len(A)])) if mul is not None and len(mul)>=len(A) else np.ones(len(A))
    if not np.isfinite(alpha).all() or alpha.sum()<=0:alpha=np.ones(len(A))
    alpha/=alpha.sum()
    G=torch.zeros_like(orig)
    for w,(i,y,j) in zip(alpha,meta,strict=True):
        G[:,y]+=float(w)*xx[i]
        if j>=0:G[:,j]-=float(w)*xx[i]
    upper=float((radii*G.norm(dim=0)).sum())-float(alpha@c)
    # Conservative numerical slack covers FP32 completion norm tolerance.
    slack=2e-6*float(G.norm(dim=0).sum())+1e-8
    if lower>upper+slack:raise RuntimeError("invalid primal/dual certificate")
    return candidate,active,dict(rank=rank,row_dim=d,active_columns=k,primal_margin_lower=lower,
        dual_margin_upper=upper+slack,duality_gap=max(0.,upper+slack-lower),solver_success=bool(result.success),
        solver_iterations=int(result.nit),solver_message=str(result.message),max_norm_error=norm_error,
        initial_min_margin=g0,multiplier_count=len(alpha),unsupported_columns_preserved=int(absent.sum()),
        training_only=True,release_permitted=False)
