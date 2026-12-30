"""One reusable lower-triangular layout inverse; no unbound payload cache."""
from dataclasses import dataclass
from hashlib import sha256,shake_256
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.readplan import _layout
from ..hkb.superposition import Memory,LIMIT,TOL,_field


def fwht(x):
    """Normalized Sylvester-Hadamard transform for a batch of row vectors."""
    data=np.array(x,dtype=float,copy=True,order="C")
    n=data.shape[-1]
    require(n in (256,512),"HKB width")
    data=data.reshape(-1,n)
    step=1
    while step<n:
        blocks=data.reshape(-1,n//(2*step),2,step)
        a,b=blocks[:,:,0,:].copy(),blocks[:,:,1,:].copy()
        blocks[:,:,0,:]=a+b
        blocks[:,:,1,:]=a-b
        step*=2
    return data/np.sqrt(n)


def signs_and_indices(page,seed):
    width=len(page.vector)
    signs=[];indices=[]
    for slot in page.slots:
        bits=np.unpackbits(np.frombuffer(shake_256(encode(["hkb.bind.v1",seed,slot.key])).digest(width//8),dtype=np.uint8))
        signs.append(1.-2.*bits)
        cols=np.array([j for i in slot.indices() for j in (3*i,3*i+1,3*i+2,192+i)],dtype=int)
        # Exact Wave14 basis(width) subset.
        ids=cols*(width//256)
        if width==512:ids+=cols%2
        indices.append(ids)
    return np.asarray(signs),indices


def rhs(page,seed):
    signs,indices=signs_and_indices(page,seed)
    full=fwht(signs*page.vector)
    return np.concatenate([r[idx] for r,idx in zip(full,indices,strict=True)]),signs,indices


def synthesis(x,signs,indices):
    arr=np.zeros_like(signs)
    i=0
    for j,k in enumerate(indices):
        arr[j,k]=x[i:i+len(k)]
        i+=len(k)
    require(i==len(x),"layout size")
    return np.sum(fwht(arr)*signs,axis=0)


def solve(l,b,solver):
    if solver=="scipy":
        from scipy.linalg import solve_triangular
        y=solve_triangular(l,b,lower=True,check_finite=False)
        return solve_triangular(l,y,lower=True,trans="T",check_finite=False)
    require(solver=="numpy","solver")
    return np.linalg.solve(l.T,np.linalg.solve(l,b))


def _digest(layout,n,payload):
    h=sha256(encode(["purple.page-plan.v1",layout,n]))
    h.update(payload)
    return h.hexdigest()


@dataclass(frozen=True)
class PagePlan:
    layout: str
    n: int
    lower: bytes
    digest: str

    @classmethod
    def compile(cls,memory,key):
        require(type(memory) is Memory and memory.current() and memory.content_current(),"intact current memory required")
        p=next((p for p in memory.pages if any(s.key==key for s in p.slots)),None)
        require(p is not None,"unknown slot")
        a=p.design(memory.seed)
        n=a.shape[1]
        singular=np.linalg.svd(a,compute_uv=False)
        require(len(singular)==n and singular[0]<=LIMIT*singular[-1],"ill-conditioned layout")
        gram=a.T@a
        l=np.linalg.cholesky(gram)
        require(np.max(np.abs(l@l.T-gram))<1e-10,"factor error")
        lower=l[np.tril_indices(n)].astype("<f8").tobytes()
        layout=_layout(memory,p)
        require(memory.current(), "generation changed during compile")
        return cls(layout,n,lower,_digest(layout,n,lower))

    def content_current(self):
        try:
            return (type(self.n) is int and 0<self.n<=512 and type(self.lower) is bytes
                    and len(self.lower)==self.n*(self.n+1)//2*8
                    and self.digest==_digest(self.layout,self.n,self.lower))
        except (ValueError,TypeError,OverflowError):
            return False

    def recover_all(self,memory,key,*,solver="numpy"):
        if not memory.current():return "stale",None
        if not memory.content_current():return "interference",None
        if not self.content_current():return "invalid_plan",None
        page=next((p for p in memory.pages if any(s.key==key for s in p.slots)),None)
        if page is None:return "missing",None
        if self.layout!=_layout(memory,page):return "stale_layout",None
        l=np.zeros((self.n,self.n))
        l[np.tril_indices(self.n)]=np.frombuffer(self.lower,"<f8")
        if not np.isfinite(l).all() or np.any(l.diagonal()<=0):return "invalid_plan",None
        b,signs,indices=rhs(page,memory.seed)
        if len(b)!=self.n:return "invalid_plan",None
        try:x=solve(l,b,solver)
        except np.linalg.LinAlgError:return "interference",None
        if not np.isfinite(x).all() or np.max(np.abs(synthesis(x,signs,indices)-page.vector))>TOL:
            return "interference",None
        out={};i=0
        for slot,idx in zip(page.slots,indices,strict=True):
            f=_field(slot,x[i:i+len(idx)])
            if f is None:return "interference",None
            out[slot.key]=f
            i+=len(idx)
        if not memory.current():return "stale",None
        return "recovered",out

    def recover(self,memory,key,*,solver="numpy"):
        status,rows=self.recover_all(memory,key,solver=solver)
        return status,None if rows is None else rows[key]

    def nbytes(self):
        return len(encode([self.layout,self.n,self.digest]))+len(self.lower)
