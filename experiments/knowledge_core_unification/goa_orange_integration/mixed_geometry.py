"""Readout-neutral mixed convex constraint certificates on missing facets."""
from dataclasses import dataclass,field
import numpy as np
from .partial_constraint_geometry import _problem as linear_problem, partial_membership
from .partial_ball_geometry import _problem as ball_problem, partial_ball_membership
from .prepared_facet_metric import _validate

@dataclass(frozen=True)
class MixedDecision:
    state:int
    method:str
    certificate_weights:tuple=()
    certified_lower:float|None=None
    pair_checks:int=0
    dual_calls:int=0
    proposal_evals:int=0
    execution_permitted:bool=field(default=False,init=False)

def _prepare(region,centers,radii,point,weights,tolerance):
    off,A,lpad=linear_problem(region,point,tolerance)
    L,U,_,bpad,known=ball_problem(centers,radii,point,weights,tolerance)
    if len(off)+len(L)>32:raise ValueError('mixed aggregate violation row cap')
    c=np.asarray(centers,dtype=np.float64)[:,~known,:].copy()
    w=np.ones(len(known)) if weights is None else np.asarray(weights,dtype=np.float64)
    w=w[~known].copy()
    # Full operand scale, not a cancellation residual. Known contributions
    # already protected by the independent stock pads.
    scale=max(1.,float(np.max(np.abs(off))),float(np.max(np.abs(L))),float(np.abs(A).sum(axis=(1,2)).max()),float(4*w.sum()))
    margin=max(float(lpad.max()),float(bpad.max()))+(2e-10+2048*np.finfo(float).eps)*scale
    return off,A,L,c,w,margin,U,known

def _simplex_projection(z):
    # Translation invariance helps avoid ill-conditioned huge common offsets.
    z=z-z.max(axis=-1,keepdims=True)
    s=np.sort(z,axis=-1)[:,::-1]
    t=(np.cumsum(s,axis=-1)-1)/np.arange(1,4)
    k=(s>t).sum(-1)-1
    p=np.maximum(z-t[np.arange(len(z)),k,None],0.)
    return p

def _support(problem,lam):
    off,A,L,c,w,pad,_,_=problem
    a=np.asarray(lam,dtype=np.float64);n=len(off)+len(L)
    if a.shape!=(n,) or not np.isfinite(a).all() or (a<0).any():return None
    with np.errstate(over='ignore',invalid='ignore'):total=a.sum()
    if not np.isfinite(total) or total<=0:return None
    a=a/total;al,ab=a[:len(off)],a[len(off):]
    linear=np.sum(al[:,None,None]*A,axis=0)
    beta=ab.sum()
    # p is only an internal evaluation location. Any p (even nonoptimal)
    # supplies a valid tangent lower bound; no completed point escapes.
    if beta>1e-14 and len(w) and (w.min()*beta)>1e-100:
        z=np.sum(ab[:,None,None]*c,axis=0)-linear/(2*w[:,None])
        z=z/beta
        p=_simplex_projection(z)
    else:
        p=np.eye(3)[np.argmin(linear,axis=-1)]
    if not np.isfinite(p).all():return None
    delta=p[None]-c
    row=np.r_[off+np.sum(A*p[None],axis=(1,2)),L+np.sum(delta**2*w[None,:,None],axis=(1,2))]
    grad=linear+2*w[:,None]*np.sum(ab[:,None,None]*delta,axis=0)
    base=float(np.sum(a*row))
    support=base+float(np.sum(np.min(grad,axis=-1)-np.sum(grad*p,axis=-1)))
    # _validate permits an absolute 1e-10 simplex sum deviation. A linear
    # form over those points differs from exact simplex minimum by at most
    # 1e-10 times max absolute gradient per plane.
    support-=1.01e-10*float(np.max(np.abs(grad),axis=-1).sum())
    return a,support-pad,row,support

def _certificate(problem,lam):
    out=_support(problem,lam)
    if out is not None and out[1]>0:return tuple(map(float,out[0])),float(out[1])
    return None

def mixed_membership(region,centers,radii,point,*,weights=None,mode='separate',max_pairs=24,max_dual_calls=3,tolerance=1e-10):
    if mode not in ('independent','separate','pair','pair_fast','dual') or type(max_pairs)is not int or not 0<=max_pairs<=64 or type(max_dual_calls)is not int or not 0<=max_dual_calls<=3:raise ValueError('bounded mixed proposal policy')
    prob=_prepare(region,centers,radii,point,weights,tolerance)
    off,A,L,c,w,pad,U,known=prob
    # Respect stock complete observations; incomplete simplexes have a
    # small numerical admission band, conservatively widened for stock bounds.
    tol=tolerance if known.all() else max(tolerance,1e-9)
    l=partial_membership(region,point,mode='independent',tolerance=tol)
    b=partial_ball_membership(centers,radii,point,weights=weights,mode='independent',tolerance=tol)
    n=len(off)+len(L)
    if l.state==-1 or b.state==-1:return MixedDecision(-1,'independent_outside')
    if l.state==b.state==1:return MixedDecision(1,'all_completions_inside')
    if known.all() or mode=='independent':return MixedDecision(0,'unresolved')
    dual_used=0
    families=(
        ('linear',lambda:partial_membership(region,point,mode='dual',tolerance=tol),0),
        ('ball',lambda:partial_ball_membership(centers,radii,point,weights=weights,mode='dual',tolerance=tol),len(off)))
    for family,solve,start in families:
        if dual_used>=max_dual_calls:break
        decision=solve();dual_used+=decision.dual_calls
        if decision.state==-1:
            a=np.zeros(n);a[start:start+len(decision.certificate_weights)]=decision.certificate_weights
            proof=_certificate(prob,a)
            # The stock family decision remains an independently checked
            # certificate, even if the mixed pad is more conservative.
            return MixedDecision(-1,'separate_'+family,*(proof or ((),None)),dual_calls=dual_used)
    if mode=='separate':return MixedDecision(0,'unresolved',dual_calls=dual_used)
    if mode in ('pair','pair_fast'):
        from scipy.optimize import minimize_scalar
        low=off+np.min(A,axis=-1).sum(-1)
        order=np.argsort(-low,kind='stable')
        other=np.argsort(-L,kind='stable')
        checks=evals=0
        for i in order:
            for j in other:
                if checks>=max_pairs:return MixedDecision(0,'pair_budget_unresolved',pair_checks=checks,dual_calls=dual_used,proposal_evals=evals)
                checks+=1;j2=len(off)+j
                def proposal(t):
                    a=np.zeros(n);a[i]=t;a[j2]=1-t
                    return a
                def objective(t):
                    nonlocal evals
                    evals+=1
                    result=_support(prob,proposal(t))
                    return -result[3] if result is not None else np.inf
                if mode=='pair_fast':
                    left,right=0.,1.
                    for _ in range(5):
                        t=.5*(left+right);evals+=1
                        result=_support(prob,proposal(t))
                        if result is None:break
                        if result[1]>0:
                            proof=_certificate(prob,proposal(t));evals+=1
                            if proof:return MixedDecision(-1,'mixed_pair',*proof,pair_checks=checks,dual_calls=dual_used,proposal_evals=evals)
                        # Envelope derivative at constrained minimizer is
                        # difference of the actual two violation rows.
                        # It steers proposals only, never certifies.
                        if result[2][i]>result[2][j2]:left=t
                        else:right=t
                fit=minimize_scalar(objective,bounds=(0.,1.),method='bounded',options={'maxiter':32,'xatol':1e-7})
                for t in (fit.x,.5):
                    proof=_certificate(prob,proposal(t));evals+=1
                    if proof:return MixedDecision(-1,'mixed_pair',*proof,pair_checks=checks,dual_calls=dual_used,proposal_evals=evals)
        return MixedDecision(0,'unresolved',pair_checks=checks,dual_calls=dual_used,proposal_evals=evals)
    if dual_used>=max_dual_calls:return MixedDecision(0,'dual_budget_unresolved',dual_calls=dual_used)
    from scipy.optimize import minimize
    scale=max(1.,float(np.abs(off).max()),float(np.abs(L).max()),float(np.abs(A).max()),float(w.sum()))
    def objective(a):
        res=_support(prob,a)
        return -res[3]/scale if res is not None else 1e20
    # Finite differences of conservative support are merely a proposal.
    fit=minimize(objective,np.full(n,1./n),bounds=[(0.,1.)]*n,constraints=[{'type':'eq','fun':lambda a:a.sum()-1.}],method='SLSQP',options={'maxiter':80,'ftol':1e-11})
    proof=_certificate(prob,fit.x)
    if proof:return MixedDecision(-1,'mixed_dual',*proof,dual_calls=dual_used+1)
    return MixedDecision(0,'unresolved',dual_calls=dual_used+1)
