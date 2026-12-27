"""Small two-constraint protected local auxiliary solver.

The solver returns a *requested* correction for the mixed-time pair. It is
not an installed frozen decoder, nor a claim about the final combined
rounded native step. Infeasibility is conditional on the declared auxiliary
radius, verified by a nonnegative dual support bound.
"""
from __future__ import annotations
import math
import torch


def _validate(A,b):
    if (not isinstance(A,torch.Tensor) or not isinstance(b,torch.Tensor) or A.ndim!=2 or A.shape[0]!=2 or not A.shape[1]
        or b.shape!=(2,) or A.dtype!=torch.float64 or b.dtype!=torch.float64 or A.device.type!='cpu' or b.device.type!='cpu'
        or not bool(torch.isfinite(A).all() and torch.isfinite(b).all())):
        raise ValueError('Two finite FP64 native signed constraint rows required')


def minnorm_two(A,b):
    """Enumerate KKT active sets (empty, one active, both active).
    Return verified numerical minimum or None, never a proof from failure.
    """
    _validate(A,b);G=A@A.T;zero=torch.zeros(A.shape[1],dtype=A.dtype);candidates=[]
    def admit(lam,active):
        if float(lam.min())<0 or not bool(torch.isfinite(lam).all()):return
        z=A.T@lam;g=A@z-b
        scale=max(1.,float(b.abs().max()),float((A@z).abs().max()))
        tol=1e-10*scale
        if not bool(torch.isfinite(z).all() and torch.isfinite(g).all()) or float(g.min()) < -tol:return
        comp=float((lam*g).abs().max());cscale=max(1.,float(lam.abs().max())*scale)
        if comp>1e-10*cscale:return
        candidates.append((float(z.norm()),z,dict(active_rows=active,multipliers=lam.tolist(),
            primal_slacks=g.tolist(),primal_tolerance=tol,complementarity_error=comp,
            stationarity_error=float((z-A.T@lam).norm()),norm=float(z.norm()),numerical_kkt_verified=True)))
    admit(torch.zeros(2,dtype=A.dtype),[])
    for i in range(2):
        if float(G[i,i])>1e-24 and float(b[i])>0:
            lam=torch.zeros(2,dtype=A.dtype);lam[i]=b[i]/G[i,i];admit(lam,[i])
    # Stable 2x2 solve; rank-ambiguous systems abstain unless single active
    # sets suffice. A failed active-set search does NOT assert infeasibility.
    eig=torch.linalg.eigvalsh(G)
    if float(eig[0])>1e-12*max(1e-24,float(eig[1])):
        admit(torch.linalg.solve(G,b),[0,1])
    if not candidates:return None
    n,z,receipt=min(candidates,key=lambda v:v[0]);return z,receipt


def support_witness(A,b,radius):
    """Every simplex lambda gives a lower bound on uniform residual slack.

    Use a bounded concave one-dimensional search; *any* returned lambda is
    an independently evaluable certificate, regardless of search quality.
    """
    _validate(A,b)
    if type(radius) not in (int,float) or not math.isfinite(radius) or radius<0:raise ValueError('Invalid auxiliary radius')
    def at(p):
        lam=torch.tensor([p,1.-p],dtype=A.dtype)
        vb=float(lam@b);support=radius*float((A.T@lam).norm())
        return vb-support,p,vb,support
    # Deterministic ternary on concave objective plus endpoints.
    lo,hi=0.,1.;best=max(at(0.),at(1.),at(.5),key=lambda q:q[0])
    for _ in range(36):
        p=lo+(hi-lo)/3.;q=hi-(hi-lo)/3.;u,v=at(p),at(q)
        best=max(best,u,v,key=lambda x:x[0])
        if u[0]<v[0]:lo=p
        else:hi=q
    best=max(best,at((lo+hi)*.5),key=lambda q:q[0]);raw,p,v,s=best
    tol=1e-9*max(1.,abs(v),abs(s),float(b.abs().max()),radius*float(A.norm()))
    return dict(lambda_values=[p,1.-p],weighted_deficit=v,support_upper_bound=s,
                raw_lower_bound=raw,numerical_guard=tol,slack_lower_bound=max(0.,raw-tol),
                radius_infeasible_witness=raw>tol)


def solve_joint(A,b,radius):
    """Minimum auxiliary norm with small uniform slack if exact target unmet.

    The inspected candidate is verified; the uniform-slack optimum is
    bracketed by an independent support witness and a feasible upper bound.
    Near-singular numerical search failure remains inconclusive.
    """
    _validate(A,b);witness=support_witness(A,b,radius)
    zero=torch.zeros(A.shape[1],dtype=A.dtype)
    primal=minnorm_two(A,b)
    if primal is not None and float(primal[0].norm())<=radius:
        z,kkt=primal;relaxation=0.
    else:
        lo=0.;hi=max(0.,float(b.max()));z=zero;relaxation=hi
        kkt=dict(active_rows=[],multipliers=[0.,0.],norm=0.,numerical_kkt_verified=True,
                 primal_slacks=(A@z-(b-hi)).tolist(),primal_tolerance=1e-10,complementarity_error=0.,stationarity_error=0.)
        # Search bracket is not a certified lower bound. Keep explicit
        # support bound separate even if an active solve was inconclusive.
        for _ in range(30):
            t=(lo+hi)*.5
            candidate=minnorm_two(A,b-t)
            if candidate is not None and float(candidate[0].norm())<=radius:
                z,kkt=candidate;hi=t;relaxation=t
            else:lo=t
    residual=(b-A@z).clamp_min(0);upper=float(residual.max())
    tol=1e-9*max(1.,float(b.abs().max()),float((A@z).abs().max()))
    if float(z.norm())>radius or witness['slack_lower_bound']>upper+tol:raise RuntimeError('Joint primal/dual numerical verification failed')
    status=('full_feasible' if upper<=tol else
            'radius_infeasible_witness' if witness['radius_infeasible_witness'] else 'inconclusive_radius_feasibility')
    return z,dict(status=status,radius=radius,projected_gram=(A@A.T).tolist(),requested_deficits=b.tolist(),residual_deficits=residual.tolist(),
        slack_upper_bound=upper,slack_lower_bound=witness['slack_lower_bound'],
        slack_gap=max(0.,upper-witness['slack_lower_bound']),relaxation_slack_used=relaxation,numerical_tolerance=tol,
        solution_norm=float(z.norm()),kkt=kkt,witness=witness,
        unbounded_full_min_norm=primal[1]['norm'] if primal is not None else None)


def rotate_null(z,A,Q):
    """Matched-norm null perturbation in protected complement of both rows."""
    n=float(z.norm())
    if n<=1e-12:return torch.zeros_like(z),True
    U,sv,_=torch.linalg.svd(A.T,full_matrices=False)
    rank=int((sv>1e-10*max(1.,float(sv.max()))).sum())
    R=U[:,:rank]
    for shift in range(1,len(z)):
        v=z.roll(shift)
        if Q.shape[1]:v=v-Q@(Q.T@v)
        if rank:v=v-R@(R.T@v)
        if Q.shape[1]:v=v-Q@(Q.T@v)
        m=float(v.norm())
        if m>1e-10:
            candidate=v*(n/m)
            cn=float(candidate.norm())
            if cn>n:candidate=candidate*(n/cn)
            scale=max(1.,n*float(A.norm()))
            if float((A@candidate).norm())<=1e-8*scale and (not Q.shape[1] or float((Q.T@candidate).norm())<=1e-8*max(1.,n)):
                return candidate,True
    return torch.zeros_like(z),False


def joint_request(read,partner,w_base,Q,*,sign,radius,margin,rotated=False):
    """Mixed-time observed pair at projected native base proposal.

    Solve the two signed *canonical pairwise* constraints for a difference
    update delta_w. Caller uses equal and opposite column halves. The
    radius is on delta_w, sqrt(2) times the auxiliary projector norm.
    """
    if (type(sign) is not int or sign not in (-1,1) or type(rotated) is not bool
        or type(margin) not in (int,float) or not math.isfinite(margin) or not 0<=margin<=2
        or read.ndim!=1 or partner.shape!=read.shape or w_base.shape!=read.shape or Q.ndim!=2 or Q.shape[0]!=len(read)
        or not all(isinstance(v,torch.Tensor) and v.dtype==torch.float64 and v.device.type=='cpu' and bool(torch.isfinite(v).all()) for v in (read,partner,w_base,Q))):
        raise ValueError('Invalid mixed-time joint native calibration')
    if Q.shape[1] and not torch.allclose(Q.T@Q,torch.eye(Q.shape[1],dtype=Q.dtype),atol=1e-9,rtol=0):raise ValueError('Nonorthogonal protection')
    stop,go=(read,partner) if sign==1 else (partner,read)
    actual=torch.stack((stop,-go))
    A=actual-(actual@Q)@Q.T if Q.shape[1] else actual
    base_margin=actual@w_base;b=margin-base_margin
    z,r=solve_joint(A,b,radius)
    null,available=rotate_null(z,A,Q)
    chosen=(null if rotated else z) if available else torch.zeros_like(z)
    if Q.shape[1] and float((Q.T@chosen).norm())>1e-8*max(1.,float(chosen.norm())):raise RuntimeError('Auxiliary left protected space')
    # Source rounding of the combined real update happens elsewhere.
    # Return equal and opposite column half, and audit both predicted
    # canonical margins; the actual native update may be clipped.
    r.update(base_proposed_margins=base_margin.tolist(),matched_null_available=available,
             rotated_control=rotated,solution_delta_margins=(actual@z).tolist(),
             chosen_delta_margins=(actual@chosen).tolist(),
             chosen_predicted_margins=(base_margin+actual@chosen).tolist(),
             chosen_auxiliary_norm=float(chosen.norm())/math.sqrt(2),
             source_kind='live_read_plus_cached_train_partner_at_unrounded_projected_base')
    return chosen*.5,r,actual
