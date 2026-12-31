"""Checked FP64 projection error envelopes for already observed source-owned states."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..y281.moments import frozen
from ..y276.bank import digest
EPS=np.finfo(np.float64).eps
def gamma(n):return (n*EPS)/(1-n*EPS)

def upper_norm(a,axis,keepdims=False):
    a=np.asarray(a,float);n=a.shape[axis]
    v=np.sqrt(np.sum(a*a,axis=axis,keepdims=keepdims,dtype=np.float64))
    return np.nextafter(v*(1+gamma(2*n+8)),np.inf)

@dataclass(frozen=True,slots=True)
class Prepared:
    x:np.ndarray
    c:np.ndarray
    bound:np.ndarray
    root:str

class Projector:
    """No factual authority. Caller must hold a currently valid source/coordinate plan.

    The analytical real-arithmetic Cauchy bound is extended by conservative FP64
    dot/subtraction error terms. This is numerically checked, not rigorous interval arithmetic.
    """
    def __init__(self,U,W):
        u=np.asarray(U,float);w=np.asarray(W,float)
        if u.ndim!=2 or w.ndim!=2 or w.shape[0]!=u.shape[0] or not 1<=u.shape[1]<=u.shape[0]<=1024 or not 1<=w.shape[1]<=4096 or not np.isfinite(u).all() or not np.isfinite(w).all() or not np.allclose(u.T@u,np.eye(u.shape[1]),atol=1e-10,rtol=0.):raise ValueError('orthogonal chart and operator')
        self.U=frozen(u);self.W=frozen(w);d,k=u.shape
        self.T=frozen(u.T@w);self.N=frozen(w-u@self.T)
        self.w_norm=upper_norm(w,0);self.n_norm=upper_norm(self.N,0);self.t_norm=upper_norm(self.T,0)
        # Bound computed N−true (W−UT) using absolute product and subtraction.
        self.n_err=upper_norm(gamma(k+2)*(abs(w)+abs(u)@abs(self.T)),0)
        self._root=digest(self.U.tobytes()+self.W.tobytes());self._issued={}
    def prepare(self,x):
        x=np.asarray(x,float);d,k=self.U.shape
        if x.ndim!=2 or x.shape[1]!=d or not len(x) or not np.isfinite(x).all() or np.max(abs(x))>1e6 or np.max(abs(self.W))>1e6:raise ValueError('observed bounded states')
        c=x@self.U;r=x-c@self.U.T
        rn=upper_norm(r,1,True);rU=r@self.U
        # r_comp versus exact x−cU^T, and rounded rU.
        r_err=upper_norm(gamma(k+2)*(abs(x)+abs(c)@abs(self.U.T)),1,True)
        ru_err=upper_norm(gamma(d+2)*abs(r)@abs(self.U),1,True)
        # xW−cT = rW; split computed r into nullspace and chart.
        primary=rn*(self.n_norm+self.n_err)+(upper_norm(rU,1,True)+ru_err)*self.t_norm+r_err*self.w_norm
        # Straight Cauchy alternative, no need to assume exact orthogonality.
        simple=(rn+r_err)*self.w_norm
        # Rounding of the returned FP64 dot products: norm products rather than a full abs matmul.
        rounding=gamma(d+2)*upper_norm(x,1,True)*self.w_norm+gamma(k+2)*upper_norm(c,1,True)*self.t_norm
        b=np.nextafter((np.minimum(primary,simple)+rounding)*(1+gamma(d+k+16)),np.inf)
        if not np.isfinite(b).all():raise ValueError('error envelope')
        p=Prepared(frozen(x),frozen(c),frozen(b),self._root);self._issued[id(p)]=p;return p
    def read(self,prepared,atol):
        if type(prepared) is not Prepared or self._issued.get(id(prepared)) is not prepared or prepared.root!=self._root:raise ValueError('unissued observation')
        if not np.isfinite(atol) or atol<0:raise ValueError('requested tolerance')
        p=prepared
        if atol==0:return p.x@self.W,np.zeros_like(p.bound,dtype=bool)
        # Exact fallback must also respect the requested tolerance versus the
        # reference batched FP64 matmul despite a different reduction order.
        if np.max(2*gamma(self.W.shape[0]+2)*upper_norm(p.x,1,True)*self.w_norm)>atol:
            return p.x@self.W,np.zeros_like(p.bound,dtype=bool)
        safe=p.bound<=atol;out=np.empty((len(p.x),self.W.shape[1]),dtype='<f8')
        full=safe.all(1);none=~safe.any(1);mixed=~(full|none)
        if full.any():out[full]=p.c[full]@self.T
        if none.any():out[none]=p.x[none]@self.W
        if mixed.any():
            out[mixed]=p.c[mixed]@self.T
            for i in np.flatnonzero(mixed):
                idx=np.flatnonzero(~safe[i]);out[i,idx]=p.x[i]@self.W[:,idx]
        return out,safe
