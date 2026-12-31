"""Finite-step monotone residual repair under the exact all-seen dose."""
import numpy as np
from ..y334.secant import step
from ..y332.geometry import old_span
TOL=1e-10

def update(M,x,y,rows,labels):
    M=np.asarray(M,dtype=float);x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    Q=old_span(rows,len(x));baseline,_=step(M,x,y,Q,2)
    if not len(rows):return baseline,dict(repaired=0,fallback=0,old_increase=0.,dose_increase=0.,new_gain=0.,old_improved=0)
    X=np.asarray(rows,dtype=float);Y=np.asarray(labels,dtype=float)
    if Y.shape!=(len(X),len(y)):raise ValueError('old labels')
    U,s,V=np.linalg.svd(X,full_matrices=False);ok=s>1e-10;Q1=V[ok].T.copy()
    R=Y-X@M;repair=Q1@((U[:,ok].T@R)/s[ok,None])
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
