"""Detached current-read EOS affine repair. No inference override.

Given real feature rows and exact current target/rival gaps, require a
signed EOS change sufficient to attain the specified role floors.
Only an independently checked, bounded candidate may be applied.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog, minimize, LinearConstraint


def bounded_affine_delta(x, stop, gaps, floors, budget, *, tol=1e-7):
    x=np.asarray(x,dtype=np.float64);stop=np.asarray(stop);gaps=np.asarray(gaps,dtype=np.float64);floors=np.asarray(floors,dtype=np.float64)
    if (x.ndim!=2 or not len(x) or stop.dtype!=np.bool_ or stop.shape!=gaps.shape or gaps.shape!=floors.shape or gaps.shape!=(len(x),)
            or not np.isfinite(x).all() or not np.isfinite(gaps).all() or not np.isfinite(floors).all()
            or np.any(np.linalg.norm(x,axis=1)==0) or not np.isfinite(budget) or budget<=0 or not 0<tol<=1e-6):
        raise ValueError('invalid current-state affine role constraints')
    A=x*np.where(stop,1.,-1.)[:,None];b=floors-gaps
    # The minimum norm correction is in the row span.
    _,sing,vh=np.linalg.svd(A,full_matrices=False)
    rank=int(np.sum(sing>max(A.shape)*np.finfo(float).eps*sing[0]))
    basis=vh[:rank].T;M=A@basis
    lp=linprog(np.zeros(rank),A_ub=-M,b_ub=-b,bounds=[(None,None)]*rank,method='highs')
    cert=dict(rank=rank,rows=len(x),budget=float(budget),lp_status=int(lp.status),lp_message=str(lp.message),accepted=False)
    if lp.status==2:
        # Farkas witness: nonnegative, unit-sum multipliers annihilate A,
        # with positive weighted required change. Recheck in original space.
        dual=linprog(-b,A_eq=np.vstack((M.T,np.ones(len(x)))),b_eq=np.r_[np.zeros(rank),1.],bounds=(0,None),method='highs')
        if dual.success:
            lam=dual.x;err=float(np.max(np.abs(lam@A)));rhs=float(lam@b)
            cert.update(farkas=lam.tolist(),farkas_annihilation_max_abs=err,farkas_required_change=rhs,
                        bounded_contradiction=bool(rhs>budget*np.linalg.norm(lam@A)+tol and np.min(lam)>=0))
        return None,cert
    if not lp.success:return None,cert
    opt=minimize(lambda z: .5*float(z@z),lp.x,jac=lambda z:z,constraints=[LinearConstraint(M,b,np.inf)],method='SLSQP',options={'maxiter':1000,'ftol':1e-12})
    delta=basis@opt.x;norm=float(np.linalg.norm(delta));shortfall=float(np.max(b-A@delta))
    cert.update(qp_success=bool(opt.success),qp_message=str(opt.message),candidate_norm=norm,max_shortfall=shortfall,delta=delta.tolist(),
                accepted=bool(opt.success and norm<=budget+tol and shortfall<=tol))
    return (delta if cert['accepted'] else None),cert
