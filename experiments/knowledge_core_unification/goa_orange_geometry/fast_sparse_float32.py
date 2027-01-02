"""Fixed feature-major FP32 CSR classifier contraction, outward FP64 reference bounds."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from .compact_sparse_read import fingerprint,readonly,up,Score,EPS,TINY
F32=np.finfo(np.float32)
@dataclass(frozen=True)
class Fast32:
    packed:np.ndarray
    error:np.ndarray
    absmax:np.ndarray
    bias:np.ndarray
    classes:np.ndarray
    labels:int
    source_digest:str
    @property
    def bytes(self):return sum(x.nbytes for x in (self.packed,self.error,self.absmax,self.bias,self.classes))+32+3*8
def pack(w,b,classes,labels):
    w=np.asarray(w,dtype=np.float64);b=np.asarray(b,dtype=np.float64);classes=np.asarray(classes,dtype=np.int64)
    if w.ndim!=2 or len(w)<2 or w.shape[1]<=0 or b.shape!=(len(w),)or classes.shape!=(len(w),)or len(set(classes))!=len(classes)or np.any(classes<0)or np.any(classes>=labels)or not np.all(np.isfinite(w))or not np.all(np.isfinite(b))or np.max(abs(w))>2**20 or np.max(abs(b))>2**20:
        raise ValueError("finite bounded frozen multiclass model")
    q=np.ascontiguousarray(w.T,dtype=np.float32);ref=q.T.astype(np.float64)
    e=up(np.max(abs(w-ref),axis=1));a=up(np.max(abs(ref),axis=1))
    return Fast32(readonly(q),readonly(e),readonly(a),readonly(b.copy()),readonly(classes.copy()),labels,fingerprint(w,b,classes))
def score32(M,X):
    if not sparse.isspmatrix_csr(X) or X.shape[1]!=M.packed.shape[0]or X.data.dtype!=np.float64 or not X.has_canonical_format or np.any(~np.isfinite(X.data))or np.any(abs(X.data)>2**20):
        raise ValueError("bounded canonical float64 CSR required")
    n=X.shape[0];nnz=np.diff(X.indptr).astype(np.int64)
    m64=(2*nnz+8)*(EPS/2);m32=(2*nnz+8)*(F32.eps/2)
    if np.any(m32>=.01):raise ValueError("too many terms for bounded FP32 accumulation")
    g64=up(m64/(1-m64));g32=up(m32/(1-m32));guards64=up((2*nnz+16)*TINY);guards32=up((2*nnz+16)*float(F32.tiny))
    Xq=X.astype(np.float32);xq=Xq.data.astype(np.float64)
    rows=np.repeat(np.arange(n,dtype=np.int64),nnz)
    def mass(a):
        s=np.bincount(rows,weights=a,minlength=n)
        return up(up(s+guards64)/np.nextafter(1-g64,-np.inf))
    mx=mass(abs(X.data));mq=mass(abs(xq));md=mass(up(abs(X.data-xq)))
    r=Xq@M.packed
    if r.dtype!=np.float32:raise ValueError("required measured sparse FP32 path")
    rr=r.astype(np.float64);q=rr+M.bias
    if not np.all(np.isfinite(q)):raise ValueError("finite contraction")
    # x*w - xq*wq = x*(w-wq) + (x-xq)*wq;
    # all per-class masses and coefficient maxima outward.
    e=up(up(mx[:,None]*M.error)+up(md[:,None]*M.absmax))
    ref_mass=up(up(mx[:,None]*up(M.absmax+M.error))+abs(M.bias))
    ref_err=up(up(g64[:,None]*ref_mass)+guards64[:,None])
    dot_err=up(up(g32[:,None]*up(mq[:,None]*M.absmax))+guards32[:,None])
    bias_err=up(up(g64[:,None]*up(abs(rr)+abs(M.bias)))+guards64[:,None])
    rad=up(up(up(e+ref_err)+dot_err)+bias_err)
    s=np.full((n,M.labels),-1e6);lo=s.copy();hi=s.copy()
    s[:,M.classes]=q;lo[:,M.classes]=np.nextafter(q-rad,-np.inf);hi[:,M.classes]=up(q+rad)
    wi=np.argmax(q,axis=1);win=M.classes[wi];ridx=np.arange(n);other=hi[:,M.classes].copy();other[ridx,wi]=-np.inf
    cert=lo[ridx,win]>np.max(other,axis=1)
    # Logical upper workspace: actual cast CSR, temporary query coordinates,
    # held mass/bounds arrays, plus conservative possible full operand copy.
    work=Xq.data.nbytes+Xq.indices.nbytes+Xq.indptr.nbytes+8*8*len(xq)+12*8*n+14*8*n*len(M.classes)+M.packed.nbytes
    return Score(s,lo,hi,win,cert,int(work))
