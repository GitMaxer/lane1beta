"""Exact packed sparse R11 bridge optimization (fixed/adaptive only).
Original correlation remains dense to preserve every possible edge's evidence.
No new model or native owner.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
from typed_geometry import require

DOSE=.02
def byte_sha(x):
    """Same row-major bytes as R11 digest, without materializing Python bytes."""
    a=np.ascontiguousarray(x);return hashlib.sha256(memoryview(a).cast('B')).hexdigest()

@dataclass(frozen=True)
class Shape:
    nin:int=32;nout:int=8;width:int=10;rank:int=2
    def __post_init__(self):
        require(all(type(v)is int for v in (self.nin,self.nout,self.width,self.rank))and
                0<self.width<self.nin and 0<self.nout<=4096 and self.nin<=8192 and self.nin*self.nout<=4*1024*1024,'bounded sparse bridge shape')
@dataclass
class PackedBridge:
    mode:str
    seed:int
    shape:Shape=Shape()
    def __post_init__(self):
        require(self.mode in ('fixed','adaptive'),'exact R11 sparse modes only')
        s=self.shape;rng=np.random.default_rng(self.seed)
        # Reproduce original edge order, not sorted columns. Order determines FP sum.
        self.support=np.stack([rng.choice(s.nin,s.width,replace=False)for _ in range(s.nout)])
        self.val=np.zeros((s.nout,s.width));self.corr=np.zeros((s.nout,s.nin))
        self.n=0;self.replacements=0;self.total_ops=0
        # Dense temporary reused for outer, exact represented difference, matrix hash,
        # and abs(correlation) candidate ranking. Not an additional learned matrix.
        self._scratch=None
    def _buf(self):
        if self._scratch is None:self._scratch=np.empty_like(self.corr)
        return self._scratch
    def release_workspace(self):self._scratch=None
    def matrix(self):
        """Public copy. No mutable scratch alias returned."""
        a=np.zeros_like(self.corr);np.put_along_axis(a,self.support,self.val,axis=1);return a
    def _matrix_sha(self):
        a=self._buf();a.fill(0.);np.put_along_axis(a,self.support,self.val,axis=1)
        return byte_sha(a)
    def predict(self,x):
        # Original implementation is already packed. Preserve reduction order.
        return np.sum(self.val*x[self.support],axis=1)
    def predict_batch(self,x):
        """Batch×nout×width products, same innermost edge order as original."""
        x=np.asarray(x);require(x.ndim==2 and x.shape[1]==self.shape.nin and x.shape[0]<=1024,'bounded batch shape')
        # Bound product scratch to 4 MiB blocks, not one huge gather on scale.
        d=np.result_type(x,self.val);stride=max(1,(4<<20)//(d.itemsize*self.shape.nout*self.shape.width))
        y=np.empty((x.shape[0],self.shape.nout),dtype=d)
        for i in range(0,len(x),stride):
            y[i:i+stride]=np.sum(self.val[None,...]*np.take(x[i:i+stride],self.support,axis=1),axis=2)
        return y
    def update(self,x,y):
        s=self.shape;require(x.shape==(s.nin,)and y.shape==(s.nout,)and
                             np.issubdtype(x.dtype,np.floating)and np.issubdtype(y.dtype,np.floating),'original finite floating input shape')
        # All original correlation entries are evaluated and accumulated in identical
        # order/dtype. The buffer is safe to reuse after extracting a packed copy.
        a=self._buf();e=y-self.predict(x);np.multiply(e[:,None],x[None,:],out=a)
        self.corr+=a;self.n+=1;self.total_ops+=s.nout*s.nin
        dv=np.take_along_axis(a,self.support,axis=1);n=np.linalg.norm(dv)
        if n<1e-14:raise RuntimeError('zero sparse gradient')
        prev=self.val.copy();self.val+=DOSE*dv/n
        # Dense row-major norm, exact R11 reduction including the zeros;
        # compact norm may round differently and is NOT used.
        a.fill(0.);np.put_along_axis(a,self.support,self.val-prev,axis=1)
        norm=float(np.linalg.norm(a));assert abs(norm-DOSE)<2e-9,(self.mode,norm)
        return norm,self._matrix_sha(),byte_sha(self.support)
    def adapt(self,enabled:bool):
        s=self.shape;a=self._buf();changes=[]
        if enabled and self.mode=='adaptive':
            # np.argmax on row-major candidate scores selects first column on ties,
            # exactly original max(generator over increasing absent indices).
            np.abs(self.corr,out=a);np.put_along_axis(a,self.support,-np.inf,axis=1)
            rows=np.arange(s.nout);k=np.argmin(np.abs(self.val),axis=1)
            cand=np.argmax(a,axis=1);prev=self.support[rows,k].copy();v=self.val[rows,k].copy()
            mask=(a[rows,cand]>np.abs(self.corr[rows,prev])*1.15)&(np.abs(v)<=.025)
            hit=rows[mask]
            for i in hit:changes.append((int(i),int(prev[i]),int(cand[i]),float(v[i])))
            self.support[hit,k[hit]]=cand[hit];self.val[hit,k[hit]]=0.
            a.fill(0.);a[hit,prev[hit]]=0.-v[hit]
        else:a.fill(0.)
        # Dense row-major structural displacement with original zero entries.
        prune=float(np.linalg.norm(a));self.corr.fill(0.);self.replacements+=len(changes)
        return dict(changes=changes,operator_prune_dose=prune,support_sha=byte_sha(self.support),operator_sha=self._matrix_sha())
    def bytes(self):
        return dict(weight_bytes=self.val.nbytes,index_bytes=self.support.nbytes,correlation_bytes=self.corr.nbytes,
                    temporary_workspace_bytes=0 if self._scratch is None else self._scratch.nbytes,
                    persistent_array_bytes=self.val.nbytes+self.support.nbytes+self.corr.nbytes,
                    allocated_array_bytes=self.val.nbytes+self.support.nbytes+self.corr.nbytes+(0 if self._scratch is None else self._scratch.nbytes))
