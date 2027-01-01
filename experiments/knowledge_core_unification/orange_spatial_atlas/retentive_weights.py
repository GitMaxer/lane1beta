"""A04: constrained spectral mass and exact compact apportionment.

Independent coordinate blocks are unchanged by transport; also constrain
their fraction of norm (mass) for each declared update support.
No native permission, no claim of preserved readout.
"""
import numpy as np
from scipy.optimize import minimize
from .weighted_spectrum import WeightedGeometry
from .learned_spectrum import differences

Q=65536


def protections(omega):
    """Protected rows for each one-axis move and each whole local factor."""
    z=np.asarray(omega)
    if z.shape!=(32,5) or not np.isfinite(z).all():raise ValueError("one spectral band")
    return np.stack([np.all(z[:,g]==0,axis=1) for g in [(0,),(1,),(2,),(3,),(4,),(0,1),(3,4)]])


def _fit(x,y,protected,ridge,ratio):
    u=np.full(32,1/32);P=np.asarray(protected,dtype=float);floor=np.full(32,1e-4);floor[:5]=.005
    A=x.T@x/len(x)+ridge*np.eye(32);b=x.T@y/len(x)+ridge*u
    target=ratio*(P@u)
    result=minimize(lambda w: .5*w@A@w-b@w,u,jac=lambda w:A@w-b,
        bounds=list(zip(floor,np.ones(32))),
        constraints=[dict(type="eq",fun=lambda w:w.sum()-1.,jac=lambda w:np.ones(32)),
                     dict(type="ineq",fun=lambda w:P@w-target,jac=lambda w:P)],
        method="SLSQP",options=dict(ftol=1e-12,maxiter=300))
    w=result.x
    if not result.success or not np.isfinite(w).all() or abs(w.sum()-1)>1e-10 or np.min(w-floor)<-1e-10 or np.min(P@w-target)<-1e-10:return u,False
    return w,True


def quantize(weights, protected, *, ratio=1.):
    """Largest-remainder exact 16-bit apportionment, with strict integer guards.
    A candidate failing guards is refused, rather than silently relaxing.
    Uniform fallback is always feasible for 0<=ratio<=1.
    """
    w=np.asarray(weights,dtype=float);P=np.asarray(protected)
    if w.shape!=(32,) or not np.isfinite(w).all() or np.any(w<=0) or abs(w.sum()-1)>1e-9 or P.ndim!=2 or P.shape[1]!=32 or P.dtype!=np.bool_ or not 0<=ratio<=1:
        raise ValueError("valid positive weights and protection masks")
    raw=w*Q;c=np.floor(raw).astype(np.int64)
    need=Q-c.sum()
    if not 0<=need<=32:raise ValueError("invalid apportionment")
    order=np.argsort(-(raw-c),kind="stable");c[order[:need]]+=1
    minimum=np.full(32,7);minimum[:5]=328
    # Uniform band count 2048 per plane, exact integer predicate.
    target=np.ceil(ratio*P.sum(1)*2048).astype(np.int64)
    valid=bool(c.sum()==Q and np.all(c>=minimum) and np.all(c<=65535) and np.all(P@c>=target))
    if not valid:return np.full(32,2048,dtype="<u2"),False
    return c.astype("<u2"),True


def unpack(counts, protected, *,ratio=1.):
    c=np.asarray(counts);P=np.asarray(protected)
    if c.shape!=(32,) or c.dtype!=np.dtype("<u2")or P.ndim!=2 or P.shape[1]!=32 or P.dtype!=np.bool_ or not 0<=ratio<=1:
        raise ValueError("canonical packed weights")
    x=c.astype(np.int64);minimum=np.full(32,7);minimum[:5]=328
    if x.sum()!=Q or np.any(x<minimum) or np.any(P@x<np.ceil(ratio*P.sum(1)*2048)):
        raise ValueError("packed guard mismatch")
    return x.astype(float)/Q


def calibrate_retentive(base,fit_a,fit_b,fit_y,cal_a,cal_b,cal_y,*,ratio=1.,packed=False,balanced=False,repaired=False):
    df=differences(fit_a,fit_b);dc=differences(cal_a,cal_b);yf=np.asarray(fit_y,dtype=float);yc=np.asarray(cal_y,dtype=float)
    if yf.shape!=(len(df),)or yc.shape!=(len(dc),)or not np.isfinite(np.r_[yf,yc]).all()or np.any((np.r_[yf,yc]<0)|(np.r_[yf,yc]>1))or not 0<=ratio<=1:
        raise ValueError("bounded observations and retention ratio")
    if (balanced or repaired) and not packed:raise ValueError("integer method requires packing")
    ws=[];info=[]
    for start in range(0,len(base.omega),32):
        omega=base.omega[start:start+32];X=np.cos(df@omega.T);C=np.cos(dc@omega.T);P=protections(omega)
        u=np.full(32,1/32);opts=[(float(np.mean((C@u-yc)**2)),"uniform",u,"uniform")];refused=0
        for ridge in (.0001,.001,.01,.05):
            w,ok=_fit(X,yf,P,ridge,ratio)
            if not ok:refused+=1;continue
            method="float"
            if packed:
                if repaired:
                    from .balanced_packing import repaired_quantize
                    c,ok,method=repaired_quantize(w,P,ratio=ratio)
                elif balanced:
                    from .balanced_packing import balanced_quantize
                    c,ok,method=balanced_quantize(w,P,ratio=ratio)
                else:c,ok=quantize(w,P,ratio=ratio);method="largest_remainder"
                if not ok:refused+=1;continue
                w=unpack(c,P,ratio=ratio)
            opts.append((float(np.mean((C@w-yc)**2)),ridge,w,method))
        error,choice,w,method=min(opts,key=lambda x:x[0]);ws.append(w);info.append(dict(choice=choice,error=error,refused=refused,method=method))
    return WeightedGeometry(base,np.concatenate(ws)),tuple(info)
