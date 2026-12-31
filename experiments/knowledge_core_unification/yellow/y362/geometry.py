"""Fused exact repair geometry; optional guarded chronological QR."""
import numpy as np
from ..y334.secant import step
from ..y335.span import Span
TOL=1e-10

def geometry(rows,width):
    if not len(rows):return np.empty((width,0)),np.empty((0,0)),np.empty(0)
    X=np.asarray(rows,dtype=float);U,s,V=np.linalg.svd(X,full_matrices=False);ok=s>1e-10
    return V[ok].T.copy(),U[:,ok].T,s[ok]

def apply(M,x,y,rows,labels,Q,repair):
    M=np.asarray(M,dtype=float);x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    baseline,_=step(M,x,y,Q,2)
    if not len(rows):return baseline,dict(repaired=0,fallback=0,old_increase=0.,dose_increase=0.,new_gain=0.,old_improved=0)
    X=np.asarray(rows,dtype=float);Y=np.asarray(labels,dtype=float)
    if Y.shape!=(len(X),len(y)):raise ValueError('old labels')
    R=Y-X@M
    u=x-Q@(Q.T@x);n=float(np.linalg.norm(u));e=y-x@M
    after=baseline.copy();repaired=fallback=old_improved=0;gain=0.
    if n>1e-8:
        v=u/n
        for j in range(len(y)):
            d=repair[:,j];dn=float(np.linalg.norm(d));radius=float(np.linalg.norm(baseline[:,j]-M[:,j]))
            if dn<=1e-12 or radius<=1e-12 or abs(e[j])<=1e-12:continue
            direction=d/dn;sgn=float(np.sign(e[j]));a=sgn*float(x@direction)
            if a<=0:continue
            beta=min(dn,radius*a/float(np.hypot(n,a)));alpha=float(np.sqrt(max(0.,radius*radius-beta*beta)))
            p=sgn*alpha*v+beta*direction;progress=sgn*float(x@p)
            if progress<=0:continue
            p*=min(1.,abs(e[j])/progress);candidate=M[:,j]+p;actual=candidate-M[:,j]
            prior=abs(R[:,j]);newprior=abs(Y[:,j]-X@candidate);base_new=abs(y[j]-float(x@baseline[:,j]));cand_new=abs(y[j]-float(x@candidate))
            if (np.max(newprior-prior)>TOL or float(np.linalg.norm(actual))>radius+TOL or cand_new>base_new+TOL):
                fallback+=1;continue
            if np.array_equal(candidate,baseline[:,j]):continue
            after[:,j]=candidate;repaired+=1;gain+=base_new-cand_new;old_improved+=int(np.sum(prior-newprior>1e-9))
    oldinc=float(np.max(abs(Y-X@after)-abs(R)))
    doseinc=float(np.max(np.linalg.norm(after-M,axis=0)-np.linalg.norm(baseline-M,axis=0)))
    newinc=float(np.max(abs(y-x@after)-abs(y-x@baseline)))
    assert oldinc<=TOL and doseinc<=TOL and newinc<=TOL
    return after,dict(repaired=repaired,fallback=fallback,old_increase=max(0.,oldinc),dose_increase=max(0.,doseinc),new_gain=gain,old_improved=old_improved)


def fused(M,x,y,rows,labels):
    Q,Ut,s=geometry(rows,len(x))
    repair=None
    if len(rows):
        R=np.asarray(labels,dtype=float)-np.asarray(rows,dtype=float)@M
        repair=Q@((Ut@R)/s[:,None])
    return apply(M,x,y,rows,labels,Q,repair)

class Repair:
    def __init__(self,width,fields):
        self.span=Span(width);self.labels=[];self.M=np.zeros((width,fields));self.qr=0;self.svd=0
    def add(self,x,y):
        rows=self.span.rows;Q=self.span.basis;labels=self.labels
        if not rows:
            a,r=apply(self.M,x,y,rows,labels,Q,None)
        elif not self.span.fallback and Q.shape[1]==len(rows) and self.span._rinv.shape==(len(rows),len(rows)):
            R=np.asarray(labels,dtype=float)-np.asarray(rows,dtype=float)@self.M
            D=Q@(self.span._rinv.T@R)
            # Guard condition and exact actual finite-step certificate remain in apply.
            try:a,r=apply(self.M,x,y,rows,labels,Q,D);self.qr+=1
            except (ValueError,AssertionError):a,r=fused(self.M,x,y,rows,labels);self.svd+=1
        else:a,r=fused(self.M,x,y,rows,labels);self.svd+=1
        self.M=a;self.span.add(x);self.labels.append(np.asarray(y,dtype=float).copy());return r
