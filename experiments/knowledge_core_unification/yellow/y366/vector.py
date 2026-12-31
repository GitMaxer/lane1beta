"""Vectorized monotone field update, no cross-field compromise."""
import numpy as np
from ..y334.secant import step
from ..y335.span import Span
from ..y362.geometry import geometry
TOL=1e-10

def apply(M,x,y,rows,labels,Q,D):
    M=np.asarray(M,dtype=float);x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    baseline,_=step(M,x,y,Q,2)
    if not len(rows):return baseline,dict(repaired=0,fallback=0,old_increase=0.,dose_increase=0.,new_gain=0.,old_improved=0)
    X=np.asarray(rows,dtype=float);Y=np.asarray(labels,dtype=float)
    if Y.shape!=(len(X),len(y)):raise ValueError('old labels')
    R=Y-X@M;u=x-Q@(Q.T@x);n=float(np.linalg.norm(u));e=y-x@M
    after=baseline.copy();repaired=fallback=old_improved=0;gain=0.
    if n>1e-8:
        dn=np.linalg.norm(D,axis=0);radius=np.linalg.norm(baseline-M,axis=0);sgn=np.sign(e)
        direction=np.divide(D,dn[None,:],out=np.zeros_like(D),where=dn[None,:]>1e-12)
        a=sgn*(x@direction);valid=(dn>1e-12)&(radius>1e-12)&(abs(e)>1e-12)&(a>0)
        beta=np.where(valid,np.minimum(dn,radius*a/np.hypot(n,a)),0.)
        alpha=np.sqrt(np.maximum(0.,radius*radius-beta*beta))
        p=(u/n)[:,None]*(sgn*alpha)[None,:]+direction*beta[None,:]
        progress=sgn*(x@p);valid&=progress>0
        scale=np.minimum(1.,np.divide(abs(e),progress,out=np.zeros_like(e),where=progress>0))
        candidate=M+p*scale[None,:];actual=candidate-M
        prior=abs(R);newprior=abs(Y-X@candidate);base_new=abs(y-x@baseline);cand_new=abs(y-x@candidate)
        safe=(np.max(newprior-prior,axis=0)<=TOL)&(np.linalg.norm(actual,axis=0)<=radius+TOL)&(cand_new<=base_new+TOL)
        fallback=int(np.count_nonzero(valid&~safe));keep=valid&safe&np.any(candidate!=baseline,axis=0)
        after[:,keep]=candidate[:,keep];repaired=int(np.count_nonzero(keep));gain=float(np.sum((base_new-cand_new)[keep]));old_improved=int(np.sum((prior-newprior[:, :])[:,keep]>1e-9))
    oldinc=float(np.max(abs(Y-X@after)-abs(R)))
    doseinc=float(np.max(np.linalg.norm(after-M,axis=0)-np.linalg.norm(baseline-M,axis=0)))
    newinc=float(np.max(abs(y-x@after)-abs(y-x@baseline)))
    assert oldinc<=TOL and doseinc<=TOL and newinc<=TOL
    return after,dict(repaired=repaired,fallback=fallback,old_increase=max(0.,oldinc),dose_increase=max(0.,doseinc),new_gain=gain,old_improved=old_improved)

def fused(M,x,y,rows,labels):
    Q,Ut,s=geometry(rows,len(x))
    D=None
    if len(rows):
        R=np.asarray(labels,dtype=float)-np.asarray(rows,dtype=float)@M
        D=Q@((Ut@R)/s[:,None])
    return apply(M,x,y,rows,labels,Q,D)

class VectorRepair:
    def __init__(self,width,fields):
        self.span=Span(width);self.labels=[];self.M=np.zeros((width,fields));self.qr=0;self.svd=0
    def add(self,x,y):
        rows=self.span.rows;Q=self.span.basis;labels=self.labels
        if not rows:a,r=apply(self.M,x,y,rows,labels,Q,None)
        elif not self.span.fallback and Q.shape[1]==len(rows) and self.span._rinv.shape==(len(rows),len(rows)):
            R=np.asarray(labels,dtype=float)-np.asarray(rows,dtype=float)@self.M;D=Q@(self.span._rinv.T@R)
            try:a,r=apply(self.M,x,y,rows,labels,Q,D);self.qr+=1
            except (ValueError,AssertionError):a,r=fused(self.M,x,y,rows,labels);self.svd+=1
        else:a,r=fused(self.M,x,y,rows,labels);self.svd+=1
        self.M=a;self.span.add(x);self.labels.append(np.asarray(y,dtype=float).copy());return r
