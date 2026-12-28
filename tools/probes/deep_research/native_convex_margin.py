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
def convex_margin_sphere_fit(anchor,x,labels,ids,*,eos,max_iter=150,block=1024,radius_cap=1.0,protected_features=None,priority_floor=None):
    if type(max_iter) is not int or not 1<=max_iter<=300:raise ValueError("solver budget")
    if type(radius_cap) not in (int,float) or not np.isfinite(radius_cap) or not 1<=radius_cap<=2:raise ValueError("explicit bounded supported radius cap required")
    xx,cols,gold,stop,active=_validate(anchor,x,labels,ids,eos)
    n,d=xx.shape;k=len(active)
    floors={} if priority_floor is None else priority_floor
    if (type(floors) is not dict or len(floors)>=n or any(type(i) is not int or not 0<=i<n or type(v) not in (int,float) or not np.isfinite(v) or not 0<=v<=1 for i,v in floors.items())):
        raise ValueError("invalid bounded priority margin floors")
    if n>256 or k>64:raise ValueError("convex probe budget")
    protected_basis=None;protected=None
    joined=xx
    if protected_features is not None:
        if (not isinstance(protected_features,torch.Tensor) or protected_features.device.type!="cpu" or protected_features.ndim!=2
            or protected_features.shape[1]!=d or not 1<=len(protected_features)<=256 or not torch.is_floating_point(protected_features)
            or not bool(torch.isfinite(protected_features).all()) or not bool((protected_features.norm(dim=1)>0).all())):
            raise ValueError("invalid bounded protected feature matrix")
        protected=protected_features.double();_,sp,vp=torch.linalg.svd(protected,full_matrices=False)
        rp=int((sp>max(protected.shape)*torch.finfo(sp.dtype).eps*sp.max()).sum())
        protected_basis=vp[:rp].T.contiguous();joined=torch.cat((xx,protected),dim=0)
    _,s,vh=torch.linalg.svd(joined,full_matrices=False)
    rank=int((s>max(joined.shape)*torch.finfo(xx.dtype).eps*s.max()).sum())
    if not 0<rank<d or rank*k>4096:raise ValueError("row space requires nonempty complement and bounded optimization")
    basis=vh[:rank].T.contiguous()
    z=(xx@basis).numpy();orig=anchor[:,cols].double();base_r=orig.norm(dim=0).numpy();r=base_r*radius_cap
    if not np.all(r>0):raise ValueError("zero supported source radius")
    absent=torch.ones(len(ids),dtype=torch.bool);absent[cols]=False
    fixed=_fixed_max(anchor,xx,absent,block).numpy()
    A=[];c=[];meta=[];objective_rows=[]
    for i,y in enumerate(gold.tolist()):
        for j in range(k):
            if j==y:continue
            u=np.zeros((k,rank));u[y]=z[i];u[j]=-z[i]
            A.append(u.reshape(-1));c.append(float(floors.get(i,0.)));meta.append((i,y,j));objective_rows.append(i not in floors)
        if np.isfinite(fixed[i]):
            u=np.zeros((k,rank));u[y]=z[i]
            A.append(u.reshape(-1));c.append(float(fixed[i])+float(floors.get(i,0.)));meta.append((i,y,-1));objective_rows.append(i not in floors)
    A=np.asarray(A);c=np.asarray(c);v0=(orig.T@basis).numpy().reshape(-1)
    objective_rows=np.asarray(objective_rows,dtype=bool)
    if not objective_rows.any():raise ValueError("no optimization constraints")
    g0=float(np.min((A@v0-c)[objective_rows]))
    a1=np.column_stack((A,-objective_rows.astype(np.float64)))
    def linear(v):return a1@v-c
    def ball(v):return r*r-np.square(v[:-1].reshape(k,rank)).sum(axis=1)
    def balljac(v):
        jac=np.zeros((k,k*rank+1))
        for j in range(k):jac[j,j*rank:(j+1)*rank]=-2*v[j*rank:(j+1)*rank]
        return jac
    grad=np.zeros(k*rank+1);grad[-1]=-1
    constraints=[dict(type="ineq",fun=linear,jac=lambda v:a1),dict(type="ineq",fun=ball,jac=balljac)]
    eqcount=0;eqtarget=None
    if protected_basis is not None:
        P=(protected_basis.T@basis).numpy();rp=P.shape[0];eqcount=k*rp
        E=np.zeros((eqcount,k*rank+1))
        for j in range(k):E[j*rp:(j+1)*rp,j*rank:(j+1)*rank]=P
        eqtarget=(orig.T@protected_basis).numpy().reshape(-1)
        constraints.insert(0,dict(type="eq",fun=lambda v:E@v-eqtarget,jac=lambda v:E))
    result=minimize(lambda v:-v[-1],np.r_[v0,g0],jac=lambda v:grad,method="SLSQP",
          constraints=constraints,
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
    base_radii=torch.from_numpy(base_r)
    # Use only the extra norm necessary for the optimizer's observed-span
    # projection. Do not inflate the preserved, unobserved null-space energy.
    requested=torch.maximum(base_radii,inspan.norm(dim=0)).minimum(radii)
    needed=(requested.square()-inspan.square().sum(dim=0)).clamp_min(0).sqrt()
    completed=inspan+direction*needed
    candidate=anchor.clone();candidate[:,cols]=completed.to(anchor)
    actual_norm=candidate[:,cols].double().norm(dim=0)
    norm_error=float((actual_norm-requested).abs().max())
    protected_error=float((protected@(candidate[:,cols].double()-orig)).abs().max()) if protected is not None else 0.
    if protected_error>2e-6:raise RuntimeError("protected physical raw scores changed")
    if norm_error>2e-6 or not bool(torch.equal(candidate[:,absent],anchor[:,absent])):
        raise RuntimeError("source sphere or unsupported columns changed")
    measured=_margins(xx@candidate[:,cols].double(),gold,torch.from_numpy(fixed))
    opt_mask=torch.tensor([i not in floors for i in range(n)],dtype=torch.bool)
    lower=float(measured[opt_mask].min())
    floor_slack=min((float(measured[i])-float(v) for i,v in floors.items()),default=0.)
    feasible=floor_slack>=-2e-6
    # Any alpha in the probability simplex yields a valid dual upper bound
    # on the sphere as well as the ball. Compute in the original full space,
    # not the truncated basis, to avoid a numerical rank assumption in bound.
    mul=getattr(result,"multipliers",None)
    alpha=np.maximum(0.,np.asarray(mul[eqcount:eqcount+len(A)])) if mul is not None and len(mul)>=eqcount+len(A) else objective_rows.astype(np.float64)
    if not np.isfinite(alpha).all() or alpha[objective_rows].sum()<=0:alpha=objective_rows.astype(np.float64)
    # The objective margin appears only in non-priority constraints; its
    # dual normalization is therefore sum(alpha_B)=1, not sum(all alpha).
    norm_alpha=alpha[objective_rows].sum();alpha/=norm_alpha
    G=torch.zeros_like(orig)
    for w,(i,y,j) in zip(alpha,meta,strict=True):
        G[:,y]+=float(w)*xx[i]
        if j>=0:G[:,j]-=float(w)*xx[i]
    dual_base=float((base_radii*G.norm(dim=0)).sum())
    dual_constant=float(alpha@c)
    upper=radius_cap*dual_base-dual_constant
    # Equalities allow arbitrary signed multipliers; both signs are valid
    # certificates, and zero remains a valid conservative bound.
    if protected_basis is not None and mul is not None and len(mul)>=eqcount+len(A):
        beta=np.asarray(mul[:eqcount])/norm_alpha
        if np.isfinite(beta).all():
            G0=G.clone()
            for sign in (-1.,1.):
                b=sign*beta
                corrected=G0-protected_basis@torch.from_numpy(b.reshape(k,-1)).T
                db=float((base_radii*corrected.norm(dim=0)).sum());dc=float(alpha@c-b@eqtarget)
                ub=radius_cap*db-dc
                if ub<upper:G=corrected;dual_base,dual_constant,upper=db,dc,ub
    # Conservative numerical slack covers FP32 completion norm tolerance.
    slack=2e-6*float(G.norm(dim=0).sum())+1e-8
    if feasible and lower>upper+slack:raise RuntimeError("invalid primal/dual certificate")
    return candidate,active,dict(rank=rank,row_dim=d,active_columns=k,primal_margin_lower=lower,
        dual_margin_upper=upper+slack,duality_gap=max(0.,upper+slack-lower) if feasible else None,solver_success=bool(result.success),
        priority_rows=len(floors),priority_min_floor_slack=floor_slack,priority_feasible=feasible,
        objective_margin_is_B_only=bool(floors),
        solver_iterations=int(result.nit),solver_message=str(result.message),max_norm_error=norm_error,
        initial_min_margin=g0,multiplier_count=len(alpha),radius_cap=float(radius_cap),
        protected_rows=0 if protected is None else len(protected),protected_rank=0 if protected_basis is None else protected_basis.shape[1],
        protected_raw_score_max_abs_error=protected_error,
        actual_radius_ratio_min=float((actual_norm/base_radii).min()),actual_radius_ratio_max=float((actual_norm/base_radii).max()),
        radius_growth_lower_bound_zero=max(1.,(dual_constant-slack)/dual_base) if dual_base>1e-12 else None,
        radius_growth_lower_bound_point_one=max(1.,(.1+dual_constant-slack)/dual_base) if dual_base>1e-12 else None,unsupported_columns_preserved=int(absent.sum()),
        training_only=True,release_permitted=False)
