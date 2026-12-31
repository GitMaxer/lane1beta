"""Matrix-free address binding and demixing through the Walsh group.
Dense synthesis matrix is not stored. The cross-address Gram block is computed
from the transform of pairwise sign products, then solved via packed Cholesky.
The layout factor contains only structural geometry, not observed values.
"""
from functools import lru_cache
from hashlib import shake_256,sha256
from dataclasses import dataclass,field
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.superposition import LIMIT,TOL
from .memory import _T,_fields,TangentMemory
from .plan import _pin

def fwht(x):
    """Unnormalized Sylvester transform over the last dimension.
    Uses only Walsh butterflies; exact same index convention as HKB basis.
    """
    y=np.array(x,dtype=np.float64,copy=True,order="C")
    n=y.shape[-1]
    require(n in (256,512),"supported width")
    k=1
    while k<n:
        a=y.reshape(*y.shape[:-1],n//(2*k),2,k)
        left=a[...,0,:].copy();right=a[...,1,:].copy()
        a[...,0,:]=left+right;a[...,1,:]=left-right
        k*=2
    return y

def _full_indices(width):
    p=np.arange(256)*(width//256)
    if width==512:p+=np.arange(256)%2
    return p

@lru_cache(maxsize=32)
def _layout_arrays(width,seed,layout):
    """Read-only layout workspace. Budget: max32 layouts; no observed values.
    Cache bytes must be counted separately from persisted plan.
    """
    signs=[];indices=[];ranges=[];offset=0
    full=_full_indices(width)
    for key,mask in layout:
        msg=encode(["hkb.bind.v1",seed,key])
        bits=np.unpackbits(np.frombuffer(shake_256(msg).digest(width//8),dtype=np.uint8))
        signs.append(1-2*bits.astype(np.int8))
        idx=[j for i in range(64) if mask>>i&1 for j in (3*i,3*i+1,3*i+2,192+i)]
        indices.append(full[idx]);n=3*len(idx)//4;ranges.append((offset,offset+n));offset+=n
    s=np.asarray(signs,dtype=np.int8);s=np.frombuffer(s.tobytes(),dtype=np.int8).reshape(s.shape)
    ix=tuple(np.frombuffer(i.astype("<i4").tobytes(),dtype="<i4") for i in indices)
    return s,ix,tuple(ranges),offset

def layout_of(page):return tuple((s.key,s.mask) for s in page.slots)

def synthesis(coeffs,width,seed,layout):
    signs,indices,ranges,n=_layout_arrays(width,seed,layout)
    require(coeffs.shape==(n,) and np.isfinite(coeffs).all(),"finite coefficients")
    x=np.zeros((len(layout),width))
    for j,(idx,(start,end)) in enumerate(zip(indices,ranges,strict=True)):
        x[j,idx]=(coeffs[start:end].reshape(-1,3)@_T.T).ravel()
    return np.sum(fwht(x)*signs,axis=0)/np.sqrt(width)

def adjoint(signal,width,seed,layout):
    signs,indices,ranges,n=_layout_arrays(width,seed,layout)
    require(signal.shape==(width,) and np.isfinite(signal).all(),"finite page signal")
    f=fwht(signs*signal[None,:])/np.sqrt(width)
    x=np.empty(n)
    for j,(idx,(start,end)) in enumerate(zip(indices,ranges,strict=True)):
        x[start:end]=(f[j,idx].reshape(-1,4)@_T).ravel()
    return x

def gram(width,seed,layout):
    """Exact structural cross-Gram via XOR index of Walsh characters."""
    signs,indices,ranges,n=_layout_arrays(width,seed,layout)
    g=np.zeros((n,n))
    for i,(ii,(a,b)) in enumerate(zip(indices,ranges,strict=True)):
        g[a:b,a:b]=np.eye(b-a)
        for j in range(i):
            jj=indices[j];c,d=ranges[j]
            corr=fwht((signs[i]*signs[j]).astype(float))/width
            block=corr[np.bitwise_xor(ii[:,None],jj[None,:])]
            # Project both 4-coordinate simplex+level row/column blocks.
            block=block.reshape(len(ii)//4,4,len(jj)//4,4)
            red=np.einsum("ab,iajc,cd->ibjd",_T,block,_T).reshape(b-a,d-c)
            g[a:b,c:d]=red;g[c:d,a:b]=red.T
    return g

def _digest(pin,packed):
    return sha256(pin.encode()+packed).hexdigest()

def _tri_solve(l,b):
    # Explicit triangular solves: NumPy only, no optional SciPy dependency,
    # no generic O(n^3) factorization in the read path.
    n=len(b);x=np.empty(n)
    for i in range(n):x[i]=(b[i]-l[i,:i]@x[:i])/l[i,i]
    y=np.empty(n)
    for i in range(n-1,-1,-1):y[i]=(x[i]-l[i+1:,i]@y[i+1:])/l[i,i]
    return y

@dataclass(frozen=True)
class GramPlan:
    pin:str
    lower:bytes
    checksum:str
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)

    @classmethod
    def compile(cls,memory,page):
        require(type(memory)is TangentMemory and memory.current() and memory.content_current()
                and any(p is page for p in memory.pages),"current page only")
        g=gram(memory.width,memory.seed,layout_of(page))
        e=np.linalg.eigvalsh(g)
        require(e[0]>0 and e[-1]<=LIMIT**2*e[0],"ill-conditioned Gram")
        l=np.linalg.cholesky(g)
        require(np.max(np.abs(l@l.T-g))<1e-10,"unresolved factor")
        packed=l[np.tril_indices(len(l))].astype("<f8").tobytes();pin=_pin(memory,page)
        result=cls(pin,packed,_digest(pin,packed))
        object.__setattr__(result,"_seal",result.checksum)
        return result
    def nbytes(self):return len(self.pin)+len(self.checksum)+len(self.lower)
    def solve(self,memory,page):
        if not memory.current():return "stale",None
        if not memory.content_current():return "interference",None
        if self.pin!=_pin(memory,page) or not any(p is page for p in memory.pages):return "stale_layout",None
        if self._seal!=self.checksum or self.checksum!=_digest(self.pin,self.lower):return "bad_plan",None
        layout=layout_of(page);n=sum(3*s.mask.bit_count() for s in page.slots)
        if len(self.lower)!=n*(n+1)//2*8:return "bad_plan",None
        l=np.zeros((n,n));l[np.tril_indices(n)]=np.frombuffer(self.lower,"<f8")
        if not np.isfinite(l).all() or min(np.diag(l))<=0:return "bad_plan",None
        rhs=adjoint(page.vector,memory.width,memory.seed,layout)
        x=_tri_solve(l,rhs)
        if not np.isfinite(x).all() or np.max(np.abs(synthesis(x,memory.width,memory.seed,layout)-page.vector))>TOL:
            return "interference",None
        if not memory.current():return "stale",None
        return "recovered",x
    def recover(self,memory,page):
        status,x=self.solve(memory,page)
        if x is None:return status,None
        rows=_fields(page.slots,x)
        return ("recovered",rows) if rows is not None else ("interference",None)

def conjugate_gradient(memory,page,*,tol=1e-12):
    """No stored factor. Bounded iterations, residual-certified, fail closed.
    Does not itself certify conditioning: memory was independently admitted by
    dense rank+condition gate; content generation must be current.
    """
    if not memory.current():return "stale",None,0
    if not memory.content_current():return "interference",None,0
    if not any(p is page for p in memory.pages):return "stale_layout",None,0
    require(type(tol)is float and 0<tol<=1e-10,"bounded tolerance")
    w=memory.width;seed=memory.seed;layout=layout_of(page)
    rhs=adjoint(page.vector,w,seed,layout)
    x=np.zeros_like(rhs);r=rhs.copy();p=r.copy();rr=float(r@r)
    initial=np.sqrt(rr);iters=0
    for _ in range(2*len(rhs)):
        if np.sqrt(rr)<=tol*max(1.,initial):break
        gp=adjoint(synthesis(p,w,seed,layout),w,seed,layout)
        den=float(p@gp)
        if den<=0 or not np.isfinite(den):return "interference",None,iters
        a=rr/den;x+=a*p;r-=a*gp;new=float(r@r);iters+=1
        if not np.isfinite(new):return "interference",None,iters
        p=r+(new/rr)*p;rr=new
    if np.sqrt(rr)>tol*max(1.,initial):return "budget_exhausted",None,iters
    if np.max(np.abs(synthesis(x,w,seed,layout)-page.vector))>TOL:return "interference",None,iters
    rows=_fields(page.slots,x)
    if not memory.current():return "stale",None,iters
    return ("recovered",rows,iters) if rows is not None else ("interference",None,iters)
