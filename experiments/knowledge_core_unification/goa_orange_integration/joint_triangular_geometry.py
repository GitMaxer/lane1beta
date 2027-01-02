"""Conservative joint mixed violations over exact triangular coordinate cells."""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .triangular_facet_geometry import triangle_membership
from .partial_constraint_geometry import _dual_proposal
from .mixed_geometry import _simplex_projection

@dataclass(frozen=True)
class JointTriangleDecision:
    state:int
    method:str
    logical_bits:int
    certified_lower:float|None=None
    certificate_weights:tuple=()
    solver_calls:int=0
    execution_permitted:bool=field(default=False,init=False)

def _prepare(region,centers,radii,envelope,weights,tolerance):
    base=triangle_membership(region,centers,radii,envelope,weights=weights,tolerance=tolerance)
    c=np.asarray(centers,dtype=np.float64);r=np.asarray(radii,dtype=np.float64)
    A=region.a.reshape(len(region.lo),-1,2)@_SIMPLEX.T
    Avec=np.concatenate((A,-A));off=np.r_[-region.hi,region.lo]
    if len(off)+len(r)>32:raise ValueError('bounded aggregate triangle violations')
    w=np.ones(len(envelope.depths))if weights is None else np.asarray(weights,dtype=np.float64)
    absA=np.abs(region.a.reshape(len(region.lo),-1,2))@np.abs(_SIMPLEX).T
    lscale=np.maximum(1.,np.max(absA,axis=-1).sum(-1)+np.maximum(np.abs(region.lo),np.abs(region.hi)))
    bscale=np.maximum(1.,r+4*w.sum())
    margin=(tolerance+4e-10+2048*np.finfo(float).eps)*max(float(lscale.max()),float(bscale.max()))
    return (off,Avec,c,r,w,envelope.offset,envelope.scales,envelope.vertices,margin),base

def _support(problem,lam):
    off,A,c,r,w,o,s,v,pad=problem
    a=np.asarray(lam,dtype=np.float64)
    if a.shape!=(len(off)+len(r),)or not np.isfinite(a).all()or(a<0).any():return None
    with np.errstate(over='ignore',invalid='ignore'):total=float(a.sum())
    if not np.isfinite(total)or total<=0:return None
    a=a/total;al,ab=a[:len(off)],a[len(off):];lin=np.sum(al[:,None,None]*A,axis=0);beta=ab.sum()
    if beta>1e-14 and w.min()*beta>1e-100:
        z=(np.sum(ab[:,None,None]*c,axis=0)-lin/(2*w[:,None]))/beta
        local=(z-o)/s[:,None];p=o+s[:,None]*_simplex_projection(local)
    else:
        vals=np.einsum('fc,fvc->fv',lin,v);p=v[np.arange(len(v)),vals.argmin(-1)]
    if not np.isfinite(p).all():return None
    delta=p[None]-c;row=np.r_[off+np.sum(A*p[None],axis=(1,2)),np.sum(delta**2*w[None,:,None],axis=(1,2))-r]
    grad=lin+2*w[:,None]*np.sum(ab[:,None,None]*delta,axis=0)
    tangent=np.einsum('fc,fvc->fv',grad,v).min(-1)-np.sum(grad*p,axis=-1)
    lower=float(a@row+tangent.sum())-pad
    return tuple(map(float,a)),lower,row

def _cert(problem,a):
    got=_support(problem,a)
    if got is not None and got[1]>0:return got[1],got[0]
    return None

def _nonlinear(problem,indices):
    from scipy.optimize import minimize
    n=len(problem[0])+len(problem[3]);indices=np.asarray(indices,dtype=np.int64)
    def expand(a):
        v=np.zeros(n);v[indices]=a;return v
    def objective(a):
        d=_support(problem,expand(a));return -d[1] if d is not None else 1e30
    scale=max(1.,np.abs(problem[0]).max(),np.abs(problem[3]).max(),np.abs(problem[1]).max(),problem[4].sum())
    out=minimize(lambda a:objective(a)/scale,np.full(len(indices),1./len(indices)),bounds=[(0.,1.)]*len(indices),constraints=[{'type':'eq','fun':lambda a:a.sum()-1.}],method='SLSQP',options={'maxiter':80,'ftol':1e-11})
    return expand(out.x)

def joint_triangle_membership(region,centers,radii,envelope,*,weights=None,mode='separate',max_solver_calls=3,tolerance=1e-10):
    if mode not in ('independent','separate','joint')or type(max_solver_calls)is not int or not 0<=max_solver_calls<=3:raise ValueError('bounded triangle solver policy')
    prob,base=_prepare(region,centers,radii,envelope,weights,tolerance)
    bits=base.logical_bits
    if base.state or mode=='independent':return JointTriangleDecision(base.state,'independent',bits)
    off,A,c,r,w,o,s,v,pad=prob;n=len(off)+len(r);calls=0
    if calls<max_solver_calls:
        a=_dual_proposal(off,np.einsum('rfc,fvc->rfv',A,v));calls+=1
        if a is not None:
            lam=np.r_[a,np.zeros(len(r))];proof=_cert(prob,lam)
            if proof:return JointTriangleDecision(-1,'separate_linear',bits,*proof,calls)
    if calls<max_solver_calls:
        a=_nonlinear(prob,np.arange(len(off),n));calls+=1;proof=_cert(prob,a)
        if proof:return JointTriangleDecision(-1,'separate_ball',bits,*proof,calls)
    if mode=='joint'and calls<max_solver_calls:
        a=_nonlinear(prob,np.arange(n));calls+=1;proof=_cert(prob,a)
        if proof:return JointTriangleDecision(-1,'joint_mixed',bits,*proof,calls)
    return JointTriangleDecision(0,'unresolved',bits,solver_calls=calls)
