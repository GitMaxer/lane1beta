"""Orthogonal coordinate memory: separate learned geometry Q and compact coefficients C."""
import numpy as np
from ..y335.span import Span
from ..y334.secant import step
class Memory:
    def __init__(self,width,fields,cap=2):
        if type(fields) is not int or fields<1 or cap not in (1,2):raise ValueError('dimensions/cap')
        self.span=Span(width);self.fields=fields;self.cap=cap;self.C=np.empty((0,fields),dtype=np.float64);self._dense=None
    @property
    def dense(self):
        return self._dense if self._dense is not None else self.span.basis@self.C
    def predict(self,x):
        a=np.asarray(x,dtype=np.float64)
        if a.shape[-1:]!=(self.span.width,) or not np.isfinite(a).all():raise ValueError('feature')
        return a@self._dense if self._dense is not None else (a@self.span.basis)@self.C
    def add(self,x,y):
        a=np.asarray(x,dtype=np.float64);b=np.asarray(y,dtype=np.float64)
        if a.shape!=(self.span.width,) or b.shape!=(self.fields,) or not np.isfinite(a).all() or not np.isfinite(b).all() or abs(float(np.linalg.norm(a))-1)>1e-10:raise ValueError('feature/target')
        oldQ=self.span.basis;r=oldQ.shape[1];u=a-oldQ@(oldQ.T@a);n=float(np.linalg.norm(u));e=b-self.predict(a)
        if self._dense is not None:
            self._dense,rec=step(self._dense,a,b,oldQ,self.cap);self.span.add(a);return rec['applied']
        # Source history must still be appended even on refused writes.
        self.span.add(a);newQ=self.span.basis
        if self.span.fallback or (newQ.shape[1]==r and n>1e-8):
            self._dense,rec=step(oldQ@self.C,a,b,oldQ,self.cap);self.C=np.empty((0,self.fields));return rec['applied']
        if newQ.shape[1]==r:return False
        assert newQ.shape[1]==r+1 and np.array_equal(oldQ,newQ[:,:r])
        if n<=1e-8:
            self.C=np.vstack((self.C,np.zeros((1,self.fields))));return False
        # The reorthogonalized new q differs from original single projection only
        # by roundoff. No previously learned coefficient row is edited.
        self.C=np.vstack((self.C,e*min(self.cap,1/n)));return True
    def bytes(self):
        q=self.span.basis.nbytes;rows=sum(a.nbytes for a in self.span.rows);rinv=self.span._rinv.nbytes
        return dict(coefficients=self.C.nbytes,dense_fallback=0 if self._dense is None else self._dense.nbytes,basis=q,rinv=rinv,source_rows=rows,derived=q+rinv+self.C.nbytes+(0 if self._dense is None else self._dense.nbytes),with_rows=q+rinv+self.C.nbytes+rows+(0 if self._dense is None else self._dense.nbytes))
