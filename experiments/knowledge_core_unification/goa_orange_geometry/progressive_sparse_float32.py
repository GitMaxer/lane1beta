"""Refine only uncertain queries using shared stored FP32 coefficients, FP64 arithmetic."""
from dataclasses import dataclass
import numpy as np
from .fast_sparse_float32 import Fast32,pack,score32
from .compact_sparse_read import Compact,readonly,up,score,Score
@dataclass(frozen=True)
class Progressive32:
    fast:Fast32
    block:int
    error:np.ndarray
    absmax:np.ndarray
    @property
    def bytes(self):return self.fast.bytes+self.error.nbytes+self.absmax.nbytes+8
    def refinement(self):
        M=self.fast;W=M.packed.T
        if not np.shares_memory(W,M.packed):raise ValueError("refinement must share the stored coefficient matrix")
        return Compact('float32',self.block,W.shape[1],M.labels,M.classes,W,np.empty((len(M.classes),0)),self.error,self.absmax,M.bias,M.source_digest)

def pack_progressive(w,b,classes,labels,block=512):
    M=pack(w,b,classes,labels);w=np.asarray(w,dtype=np.float64);C,F=w.shape;G=(F+block-1)//block
    E=np.empty((C,G));A=np.empty((C,G))
    for g,i in enumerate(range(0,F,block)):
        d=M.packed[i:i+block].T.astype(np.float64);s=w[:,i:i+block]
        E[:,g]=up(np.max(abs(s-d),axis=1));A[:,g]=up(np.max(abs(d),axis=1))
    return Progressive32(M,block,readonly(E),readonly(A))
@dataclass(frozen=True)
class ProgressiveScore:
    output:Score
    initial_certified:np.ndarray
    refined_rows:int
    refinement_interval_checks:int
    refinement_csr_bytes:int
    refinement_workspace_upper:int
def read(M,X):
    a=score32(M.fast,X);ids=np.flatnonzero(~a.certified)
    if not len(ids):return ProgressiveScore(a,a.certified.copy(),0,0,0,0)
    x=X[ids];b=score(M.refinement(),x)
    z=a.logits.copy();lo=a.lower.copy();hi=a.upper.copy();w=a.winner.copy();c=a.certified.copy()
    z[ids]=b.logits;lo[ids]=b.lower;hi[ids]=b.upper;w[ids]=b.winner;c[ids]=b.certified
    qb=x.data.nbytes+x.indices.nbytes+x.indptr.nbytes
    work=max(a.workspace_upper,b.workspace_upper+qb+a.logits.nbytes+a.lower.nbytes+a.upper.nbytes+a.winner.nbytes+a.certified.nbytes)
    out=Score(z,lo,hi,w,c,work)
    return ProgressiveScore(out,a.certified.copy(),len(ids),len(ids)*len(M.fast.classes),qb,b.workspace_upper)
