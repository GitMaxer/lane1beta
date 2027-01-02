"""Strict compact sparse linear read, preserves frozen model winner only."""
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy import sparse
EPS=np.finfo(np.float64).eps
TINY=np.finfo(np.float64).tiny

def up(a):return np.nextafter(a,np.inf)
def fingerprint(w,b,classes):
    h=hashlib.sha256()
    for a in (np.asarray(w,dtype='<f8'),np.asarray(b,dtype='<f8'),np.asarray(classes,dtype='<i8')):
        h.update(np.asarray(a.shape,dtype='<i8').tobytes());h.update(a.tobytes(order='C'))
    return h.hexdigest()
@dataclass(frozen=True)
class Compact:
    mode:str
    block:int
    features:int
    labels:int
    classes:np.ndarray
    packed:np.ndarray
    scales:np.ndarray
    error:np.ndarray
    absmax:np.ndarray
    bias:np.ndarray
    source_digest:str
    @property
    def bytes(self):
        return sum(x.nbytes for x in (self.classes,self.packed,self.scales,self.error,self.absmax,self.bias))+32+3*8+1
def readonly(a):
    a=np.asarray(a);a.setflags(write=False);return a

def compress(w,b,classes,labels,mode,block=512):
    w=np.asarray(w,dtype=np.float64);b=np.asarray(b,dtype=np.float64);classes=np.asarray(classes,dtype=np.int64)
    if w.ndim!=2 or len(w)<2 or w.shape[1]<=0 or b.shape!=(len(w),)or classes.shape!=(len(w),)or len(set(classes))!=len(classes)or np.any(classes<0)or np.any(classes>=labels)or not np.all(np.isfinite(w))or not np.all(np.isfinite(b))or np.max(abs(w))>2**20 or np.max(abs(b))>2**20 or not isinstance(block,int)or block<=0 or mode not in ('int4','int8','float32'):
        raise ValueError("finite bounded frozen multiclass model")
    C,F=w.shape;G=(F+block-1)//block;S=np.empty((C,G))if mode!='float32'else np.empty((C,0))
    E=np.empty((C,G));A=np.empty((C,G));q=np.empty((C,F),dtype=np.float32 if mode=='float32'else np.int8)
    for g,i in enumerate(range(0,F,block)):
        sub=w[:,i:i+block]
        if mode=='float32':
            q[:,i:i+block]=sub.astype(np.float32);d=q[:,i:i+block].astype(np.float64)
        else:
            high=127 if mode=='int8'else 7;scale=np.max(abs(sub),axis=1)/high
            # If a nonzero subnormal scale rounds to zero, use a finite unit scale; exact residual bound still encloses discarded subnormals.
            scale=np.where(scale>0,scale,1.)
            S[:,g]=scale;q[:,i:i+block]=np.clip(np.rint(sub/scale[:,None]),-high,high).astype(np.int8)
            d=q[:,i:i+block].astype(np.float64)*scale[:,None]
        E[:,g]=up(np.max(abs(sub-d),axis=1));A[:,g]=up(np.max(abs(d),axis=1))
    if mode=='int4':
        flat=(q.ravel().astype(np.int16)+8).astype(np.uint8)
        if len(flat)%2:flat=np.r_[flat,np.uint8(8)]
        q=(flat[::2]|(flat[1::2]<<4)).astype(np.uint8)
    return Compact(mode,block,F,labels,readonly(classes.copy()),readonly(q),readonly(S),readonly(E),readonly(A),readonly(b.copy()),fingerprint(w,b,classes))

def _coef(model,k,idx,groups):
    if model.mode=='int4':
        pos=k*model.features+idx;n=model.packed[pos//2];val=(((n>>((pos%2)*4))&15).astype(np.int16)-8).astype(np.float64)
    else:val=model.packed[k,idx].astype(np.float64)
    if model.mode!='float32':val*=model.scales[k,groups]
    return val

@dataclass(frozen=True)
class Score:
    logits:np.ndarray
    lower:np.ndarray
    upper:np.ndarray
    winner:np.ndarray
    certified:np.ndarray
    workspace_upper:int

def score(model,X):
    if not sparse.isspmatrix_csr(X) or X.shape[1]!=model.features or X.data.dtype!=np.float64 or not X.has_canonical_format or np.any(~np.isfinite(X.data)) or np.any(abs(X.data)>2**20):
        raise ValueError("bounded canonical float64 CSR required")
    n=X.shape[0];nnz=np.diff(X.indptr).astype(np.int64)
    # Sequential reference and gather dot each at most n products and n+1
    # sums, conservative gamma_(2n+8). Bincount bound accumulations and
    # subsequent arithmetic are included via independent inflated sums.
    u=EPS/2;m=(2*nnz+8)*u
    if np.any(m>=.01):raise ValueError("too many terms for finite error budget")
    gamma=up(m/(1-m));rows=np.repeat(np.arange(n,dtype=np.int64),nnz);idx=X.indices.astype(np.int64);groups=idx//model.block;x=X.data;ax=abs(x)
    z=np.full((n,model.labels),-1e6);lo=z.copy();hi=z.copy()
    # Nextafter after arithmetic + explicit underflow allowance. For
    # nonnegative bound sums each product and addition incurs at most
    # gamma rounding plus worst-case subnormal allowance.
    guard=up((2*nnz+16)*TINY)
    def upper_sum(a):
        s=np.bincount(rows,weights=ax*a,minlength=n)
        return up(up(s+guard)/np.nextafter(1-gamma,-np.inf))
    for k,j in enumerate(model.classes):
        v=_coef(model,k,idx,groups)
        q=np.bincount(rows,weights=x*v,minlength=n)+model.bias[k]
        be=upper_sum(model.error[k,groups]);ba=upper_sum(model.absmax[k,groups])
        # true coefficient absolute sum <= decoded sum + be.
        total=up(up(2*ba+be)+up(2*abs(model.bias[k])))
        radius=up(up(be+up(gamma*total))+guard)
        z[:,j]=q;lo[:,j]=np.nextafter(q-radius,-np.inf);hi[:,j]=up(q+radius)
    compact_z=z[:,model.classes];idxwin=np.argmax(compact_z,axis=1);win=model.classes[idxwin]
    r=np.arange(n);other=hi[:,model.classes].copy();other[r,idxwin]=-np.inf
    cert=lo[r,win]>np.max(other,axis=1)
    # Conservative logical intermediate cap: per-nnz coefficient indices,
    # row map, group, abs weights, integer gather / arithmetic temporaries;
    # excludes caller-owned CSR payload and returned arrays.
    work=int(16*8*len(x)+16*8*n+2*n*len(model.classes)*8)
    return Score(z,lo,hi,win,cert,work)
