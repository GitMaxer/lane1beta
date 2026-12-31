"""Finite-cert monotone repair with compact QR-basis coefficients."""
import numpy as np
from ..y335.span import Span
from ..y366.vector import fused
TOL=1e-10

class Factor:
    def __init__(self,width,fields):
        self.span=Span(width);self.labels=[];self.C=np.empty((0,fields));self._dense=None;self.fields=fields;self.factor_steps=0;self.dense_steps=0
    @property
    def dense(self):
        return self._dense if self._dense is not None else self.span.basis@self.C
    def predict(self,x):
        a=np.asarray(x,dtype=float)
        if a.shape[-1:]!=(self.span.width,) or not np.isfinite(a).all():raise ValueError('feature')
        return a@self._dense if self._dense is not None else (a@self.span.basis)@self.C
    def add(self,x,y):
        x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
        if x.shape!=(self.span.width,) or y.shape!=(self.fields,) or not np.isfinite(x).all() or not np.isfinite(y).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('source geometry')
        oldQ=self.span.basis;oldC=self.C;rows=self.span.rows.copy();labels=self.labels;inv=self.span._rinv;rank=oldQ.shape[1]
        if self._dense is not None:
            self._dense,r=fused(self._dense,x,y,rows,labels);self.span.add(x);self.labels.append(y.copy());self.dense_steps+=1;return r
        xp=oldQ.T@x;u=x-oldQ@xp;n=float(np.linalg.norm(u))
        # Append to the guarded geometry; copy old references remain valid.
        self.span.add(x);Q=self.span.basis
        def fallback():
            self._dense,r0=fused(oldQ@oldC,x,y,rows,labels);self.C=np.empty((0,self.fields));self.labels.append(y.copy());self.dense_steps+=1;return r0
        if self.span.fallback or rank!=len(rows) or Q.shape[1]!=rank+1 or not np.array_equal(oldQ,Q[:,:rank]) or n<=1e-8:
            return fallback()
        e=y-xp@oldC;newrow=e*min(2,1/n);before=np.vstack((oldC,np.zeros((1,self.fields))));baseline=np.vstack((oldC,newrow));after=baseline.copy()
        repaired=failed=old_improved=0;gain=oldinc=doseinc=0.
        if rows:
            X=np.asarray(rows,dtype=float);Y=np.asarray(labels,dtype=float)
            Xold=X@oldQ;Xnew=X@Q;R=Y-Xold@oldC
            D=inv.T@R;dn=np.linalg.norm(D,axis=0);radius=abs(newrow);sgn=np.sign(e)
            direction=np.divide(D,dn[None,:],out=np.zeros_like(D),where=dn[None,:]>1e-12)
            a=sgn*(xp@direction);valid=(dn>1e-12)&(radius>1e-12)&(abs(e)>1e-12)&(a>0)
            beta=np.where(valid,np.minimum(dn,radius*a/np.hypot(n,a)),0.)
            alpha=np.sqrt(np.maximum(0.,radius*radius-beta*beta));p=np.vstack((direction*beta[None,:],sgn*alpha))
            qx=x@Q;progress=sgn*(qx@p);valid&=progress>0
            scale=np.minimum(1.,np.divide(abs(e),progress,out=np.zeros_like(e),where=progress>0))
            candidate=before+p*scale[None,:];actual=candidate-before
            prior=abs(R);newprior=abs(Y-Xnew@candidate);base_new=abs(y-qx@baseline);cand_new=abs(y-qx@candidate)
            safe=(np.max(newprior-prior,axis=0)<=TOL)&(np.linalg.norm(actual,axis=0)<=radius+TOL)&(cand_new<=base_new+TOL)
            failed=int(np.count_nonzero(valid&~safe));keep=valid&safe&np.any(candidate!=baseline,axis=0)
            after[:,keep]=candidate[:,keep];repaired=int(np.count_nonzero(keep));gain=float(np.sum((base_new-cand_new)[keep]));old_improved=int(np.sum((prior-newprior)[:,keep]>1e-9))
            oldinc=float(np.max(abs(Y-Xnew@after)-prior));doseinc=float(np.max(np.linalg.norm(after-before,axis=0)-radius));newinc=float(np.max(abs(y-qx@after)-base_new))
            if oldinc>TOL or doseinc>TOL or newinc>TOL:return fallback()
        self.C=after;self.labels.append(y.copy());self.factor_steps+=1
        return dict(repaired=repaired,fallback=failed,old_increase=max(0.,oldinc),dose_increase=max(0.,doseinc),new_gain=gain,old_improved=old_improved)
    def bytes(self):
        geometry=self.span.basis.nbytes+self.span._rinv.nbytes+sum(v.nbytes for v in self.span.rows)+sum(v.nbytes for v in self.labels)
        op=self.C.nbytes if self._dense is None else self._dense.nbytes
        return dict(operator=op,geometry=geometry,total=op+geometry,dense_same_geometry=self.span.width*self.fields*8+geometry,rank=self.span.basis.shape[1],dense_fallback=self._dense is not None)
