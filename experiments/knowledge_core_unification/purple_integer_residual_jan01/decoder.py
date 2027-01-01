"""Exact dyadic integer residual solve with implicit Walsh geometry only.
No dense design/dual retained. Float factor proposes integer coordinates;
exact signed integer Bx=y must hold before any canonical field recovery.
"""
from collections import Counter,OrderedDict
from dataclasses import dataclass
from hashlib import sha256,shake_256
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.superposition import LIMIT
from ..purple_compact_walsh_jan01.walsh import fwht,PairCache,exact_gram,triangular
from ..purple_shared_basis_jan01.codec import layout_key
Q=1<<40
def digest(x):return sha256(encode(x)).digest()

@dataclass(frozen=True)
class Layout:
    width:int
    seed:int
    keys:tuple
    columns:tuple
    sign_bits:bytes
    signature:str
    n:int
    @classmethod
    def from_slots(cls,ss,width,seed):
        cols=[];keys=[];signs=[]
        require(width in (256,512)and 0<2*sum(s.mask.bit_count()for s in ss)<=width,'residual geometry')
        for s in ss:
            keys.append(s.key);c=np.array([i for j in s.indices()for i in (3*j,3*j+1,3*j+2)],dtype=np.uint16)
            if width==512:c=c*2+c%2
            cols.append(c.astype('<u2').tobytes());signs.append(shake_256(encode(['hkb.bind.v1',seed,s.key])).digest(width//8))
        return cls(width,seed,tuple(keys),tuple(cols),b''.join(signs),layout_key(ss,width,seed),sum(s.mask.bit_count()for s in ss))
    @property
    def q(self):return 3*self.n  # compatibility with exact_gram
    @property
    def r(self):return 2*self.n
    @property
    def start(self):return 0
    @property
    def rows(self):return self.width
    def signs(self):return 1-2*np.unpackbits(np.frombuffer(self.sign_bits,np.uint8).reshape(len(self.keys),self.width//8),axis=1).astype(np.int8)
    def cols(self):return tuple(np.frombuffer(c,'<u2').astype(np.int64)for c in self.columns)
    def bytes(self):return len(self.sign_bits)+sum(map(len,self.columns))+len(encode([self.width,self.seed,self.keys,self.n,self.signature]))+64
    def pin(self):return digest([self.width,self.seed,self.keys,self.signature,self.n,sha256(self.sign_bits).hexdigest(),[sha256(c).hexdigest()for c in self.columns]])
    def forward_int(self,x):
        require(type(x)is np.ndarray and x.dtype==np.int64 and x.shape==(self.r,)and np.max(np.abs(x),initial=0)<=Q,'grid coordinate bounds')
        r=x.reshape(-1,2);v=np.column_stack((r,-r.sum(axis=1))).ravel()
        scatter=np.zeros((len(self.keys),self.width),dtype=np.int64);pos=0
        for i,c in enumerate(self.cols()):scatter[i,c]=v[pos:pos+len(c)];pos+=len(c)
        require(pos==self.q,'layout shape')
        return np.sum(fwht(scatter)*self.signs(),axis=0,dtype=np.int64)
    def adjoint_int(self,y):
        require(type(y)is np.ndarray and y.dtype==np.int64 and y.shape==(self.width,)and np.max(np.abs(y),initial=0)<=4*self.n*Q,'integer spectrum bounds')
        z=fwht(y[None,:]*self.signs());raw=np.concatenate([z[i,c]for i,c in enumerate(self.cols())]).reshape(self.n,3)
        return (raw[:,:2]-raw[:,2:]).ravel()
    def gram(self,pairs):
        # Direct 2n residual blocks from pair XOR spectra. No full 3n
        # polar Gram in production. All four terms int64, exact.
        signs=self.signs();columns=self.cols();sizes=[2*(len(c)//3)for c in columns]
        offsets=np.cumsum([0,*sizes]);out=np.empty((self.r,self.r),dtype=np.int64)
        reduced=[]
        for c in columns:
            c=c.reshape(-1,3);reduced.append((c[:,:2].ravel(),np.repeat(c[:,2],2)))
        for i,(a,b)in enumerate(reduced):
            i0,i1=offsets[i:i+2]
            for j in range(i,len(reduced)):
                c,d=reduced[j];j0,j1=offsets[j:j+2]
                sp=pairs.get(self,i,j,signs).astype(np.int64)
                block=sp[np.bitwise_xor.outer(a,c)]-sp[np.bitwise_xor.outer(a,d)]-sp[np.bitwise_xor.outer(b,c)]+sp[np.bitwise_xor.outer(b,d)]
                out[i0:i1,j0:j1]=block
                if i!=j:out[j0:j1,i0:i1]=block.T
        require(np.array_equal(out,out.T)and np.all(np.diag(out)==2*self.width),'invalid residual integer Gram')
        return out

@dataclass(frozen=True)
class Factor:
    layout:Layout
    lower:bytes
    condition:float
    direct:bool
    pin:bytes
    def bytes(self):return self.layout.bytes()+len(self.lower)+80
    def intact(self):return self.pin==digest([self.layout.pin().hex(),sha256(self.lower).hexdigest(),self.condition,self.direct])
def work_model(l):
    # All modeled temporaries: int Gram3n², transformed Gram2n²,
    # eig/Cholesky, packed factor expansion, Walsh scatter, exact residual.
    return 8*(5*l.q*l.q+8*l.r*l.r+12*len(l.keys)*l.width)+4096
def build_factor(l,pairs):
    if len(l.keys)==1:
        # Same signed Walsh basis is exactly orthogonal; B^TB per facet is
        # D[[2,1],[1,2]]. No factor, no float arithmetic for the solve.
        cond=float(np.sqrt(3.));lower=b'';direct=True
    else:
        gi=l.gram(pairs);g=gi.astype(float)/l.width
        # Exact diagonal block case also admits integer inverse.
        expected=np.kron(np.eye(l.n,dtype=np.int64),np.array([[2,1],[1,2]],dtype=np.int64))*l.width
        direct=np.array_equal(gi,expected)
        if direct:cond=float(np.sqrt(3.));lower=b''
        else:
            ev=np.linalg.eigvalsh(g);norm=max(1.,float(np.max(np.sum(np.abs(g),axis=1))));eps=1e-10*norm
            low=float(ev[0])-eps;high=float(ev[-1])+eps
            require(low>eps and high<=LIMIT**2*low,'rank/condition refused')
            L=np.linalg.cholesky(g);res=float(np.max(np.sum(np.abs(L@L.T-g),axis=1)))
            require(np.isfinite(res)and res<=eps and low-res>eps and high+res<=LIMIT**2*(low-res),'factor proof refused')
            cond=float(np.sqrt((high+res)/(low-res)));lower=L[np.tril_indices(l.r)].astype('<f8').tobytes()
    pin=digest([l.pin().hex(),sha256(lower).hexdigest(),cond,direct])
    return Factor(l,lower,cond,direct,pin)
class Forward:
    def __init__(self,l,cache):self.l=l;self.cache=cache
    def __matmul__(self,r):
        l=self.l;require(np.asarray(r).shape==(l.r,)and np.isfinite(r).all(),'residual vector')
        x=np.rint(np.asarray(r)*Q);require(np.max(np.abs(x),initial=0)<=Q and np.array_equal(x,np.asarray(r)*Q),'not exact dyadic grid')
        t=perf_counter_ns();y=l.forward_int(x.astype(np.int64));self.cache.stats['forward_calls']+=1;self.cache.stats['forward_ns']+=perf_counter_ns()-t
        return y.astype(float)/(Q*np.sqrt(l.width))
class Inverse:
    def __init__(self,f,cache):self.f=f;self.cache=cache
    def _solve_int(self,rhs,L=None):
        f=self.f;l=f.layout
        if f.direct:
            v=rhs.reshape(-1,2);num=np.column_stack((2*v[:,0]-v[:,1],2*v[:,1]-v[:,0]));den=3*l.width
            require(not (num%den).any(),'nonintegral direct residual')
            return (num//den).ravel()
        r=triangular(L,rhs.astype(float)/(l.width*Q),'numpy')
        x=np.rint(r*Q);require(np.isfinite(x).all()and np.max(np.abs(x),initial=0)<=2*Q,'integer solve range')
        return x.astype(np.int64)
    def __matmul__(self,raw):
        f=self.f;l=f.layout;t=perf_counter_ns();self.cache.stats['solve_attempts']+=1
        try:
            require(np.asarray(raw).shape==(l.width,)and np.isfinite(raw).all(),'residual signal')
            y=np.rint(np.asarray(raw)*np.sqrt(l.width)*Q)
            require(np.max(np.abs(y),initial=0)<=2*l.n*Q,'integer spectrum range')
            # Generic approximate codecs cannot silently round to a different
            # spectrum: enforce exact representability up to floating error
            # inherent in conversion of a legitimate lattice word.
            y=y.astype(np.int64)
            restored=y.astype(float)/(Q*np.sqrt(l.width))
            err=np.max(np.abs(restored-np.asarray(raw)),initial=0)
            tol=8*np.finfo(float).eps*max(1.,float(np.max(np.abs(raw),initial=0)))
            require(err<=tol,'noninteger spectrum')
            L=None
            if not f.direct:
                L=np.zeros((l.r,l.r));L[np.tril_indices(l.r)]=np.frombuffer(f.lower,'<f8')
            x=self._solve_int(l.adjoint_int(y),L)
            require(np.max(np.abs(x),initial=0)<=Q,'source grid range')
            z=y-l.forward_int(x)
            # At most two exact defect corrections, never accept a guessed
            # value from source or merely small floating residual.
            steps=0
            while z.any() and steps<2:
                delta=self._solve_int(l.adjoint_int(z),L);x=x+delta
                require(np.max(np.abs(x),initial=0)<=Q,'defect range')
                z=y-l.forward_int(x);steps+=1
            require(not z.any(),'integer residual verification failed')
            self.cache.stats['verified_integer']+=1;self.cache.stats['defect_steps']+=steps;self.cache.stats['direct_solves']+=int(f.direct)
            return x.astype(float)/Q
        except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):
            self.cache.stats['integer_refused']+=1;raise
        finally:self.cache.stats['solve_ns']+=perf_counter_ns()-t
class IntegerCache:
    """Geometry-only bounded cache; compatible get() with detached shared codec."""
    def __init__(self,budget=2<<20,pair_budget=128<<10,work=32<<20):
        require(type(budget)is int and type(pair_budget)is int and 0<=pair_budget<=budget and type(work)is int and work>0,'hard geometry cap')
        self.budget=budget;self.factor_budget=budget-pair_budget;self.work=work;self.pairs=PairCache(pair_budget);self.entries=OrderedDict();self.bytes=0;self.stats=Counter()
    def get(self,ss,w,seed):
        k=layout_key(ss,w,seed);f=self.entries.pop(k,None)
        if f is not None:
            if type(f)is Factor and f.layout.signature==k and f.intact():
                self.entries[k]=f;self.stats['hits']+=1
                return Forward(f.layout,self),Inverse(f,self),f.condition
            self.bytes-=f.bytes();self.stats['invalid']+=1
        l=Layout.from_slots(ss,w,seed);work=work_model(l);self.stats['peak_work']=max(self.stats['peak_work'],work);require(work<=self.work,'integer workspace cap')
        t=perf_counter_ns()
        try:f=build_factor(l,self.pairs)
        except (ValueError,np.linalg.LinAlgError):self.stats['condition_refused']+=1;raise
        self.stats['builds']+=1;self.stats['factor_ns']+=perf_counter_ns()-t
        size=f.bytes()
        if size<=self.factor_budget:
            while self.bytes+size>self.factor_budget:
                self.bytes-=self.entries.popitem(last=False)[1].bytes();self.stats['evictions']+=1
            self.entries[k]=f;self.bytes+=size;self.stats['peak_factor_bytes']=max(self.stats['peak_factor_bytes'],self.bytes)
        return Forward(l,self),Inverse(f,self),f.condition
    def accounting(self):return dict(self.stats,bytes=self.bytes+self.pairs.bytes,budget=self.budget,factor_bytes=self.bytes,factor_budget=self.factor_budget,pair=self.pairs.accounting(),work=self.work,entries=len(self.entries))
