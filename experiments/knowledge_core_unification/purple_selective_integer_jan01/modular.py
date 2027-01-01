"""Exact selected Walsh lattice coordinates via two verified finite-field duals.
Geometry-only factors/rows. CRT modulus > twice the legal signed grid bound.
The selected read is valid only for a separately authenticated exact issued page
whose complete integer identity Bx=y already passed at issuance; not an erasure
solver or candidate admission. No numeric source/decoded field cache.
"""
from collections import Counter,OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from math import isqrt
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require,encode
from ..hkb.superposition import LIMIT
from ..purple_integer_residual_jan01.decoder import Layout,Q
PRIMES=(4194301,4194287);MODULUS=PRIMES[0]*PRIMES[1];CRT_INV=pow(PRIMES[0],-1,PRIMES[1]);MAX_R=256
require(all(p>2 and p%2 and all(p%d for d in range(3,isqrt(p)+1,2))for p in PRIMES)and MODULUS>2*Q and MAX_R*(max(PRIMES)-1)**2<2**63,'exact CRT coefficient bounds')
def H(x):return sha256(encode(x)).digest()
def mod_inverse(G,p):
    require(type(G)is np.ndarray and G.dtype==np.int64 and G.ndim==2 and G.shape[0]==G.shape[1]and 0<len(G)<=MAX_R and p in PRIMES,'bounded integer Gram')
    n=len(G);I=np.eye(n,dtype=np.int64);A=np.concatenate((G%p,I),axis=1)
    for k in range(n):
        found=np.flatnonzero(A[k:,k]);require(len(found)>0,'singular modular Gram');j=k+int(found[0])
        if j!=k:A[[k,j]]=A[[j,k]]
        A[k]=(A[k]*pow(int(A[k,k]),-1,p))%p
        v=A[:,k].copy();v[k]=0;A=(A-v[:,None]*A[k][None,:])%p
    inv=A[:,n:];require(np.array_equal(A[:,:n],I)and np.array_equal((G%p@inv)%p,I),'modular inverse certificate')
    return inv.astype('<i4').tobytes()
def signed_crt(a,b):
    a=np.asarray(a,dtype=np.int64);b=np.asarray(b,dtype=np.int64);p1,p2=PRIMES
    require(a.shape==b.shape and np.all((0<=a)&(a<p1))and np.all((0<=b)&(b<p2)),'bounded residues')
    t=((b-a)%p2)*CRT_INV%p2;x=a+p1*t;x=np.where(x>MODULUS//2,x-MODULUS,x)
    require(np.max(np.abs(x),initial=0)<=Q and np.array_equal(x%p1,a)and np.array_equal(x%p2,b),'CRT coordinate outside exact signed grid')
    return x.astype(np.int64)
def condition(G,w):
    g=G.astype(float)/w;ev=np.linalg.eigvalsh(g);norm=max(1.,float(np.max(np.sum(np.abs(g),axis=1))));eps=1e-10*norm;lo=float(ev[0])-eps;hi=float(ev[-1])+eps
    require(np.isfinite(ev).all()and lo>eps and hi<=LIMIT**2*lo,'rank/condition refused');return float(np.sqrt(hi/lo))
@dataclass(frozen=True,slots=True)
class Factor:
    layout:Layout
    inverse:tuple
    condition:float
    pin:bytes
    def seal(self):return H([self.layout.pin().hex(),PRIMES,[sha256(x).hexdigest()for x in self.inverse],self.condition])
    def intact(self):return self.pin==self.seal()and len(self.inverse)==2 and all(len(x)==4*self.layout.r*self.layout.r for x in self.inverse)
    def size(self):return self.layout.bytes()+sum(map(len,self.inverse))+160
    def matrix(self,i):return np.frombuffer(self.inverse[i],'<i4').reshape(self.layout.r,self.layout.r)
@dataclass(frozen=True,slots=True)
class Dual:
    layout_sig:str
    width:int
    index:int
    words:tuple
    pin:bytes
    def seal(self):return H([self.layout_sig,self.width,self.index,PRIMES,[sha256(x).hexdigest()for x in self.words]])
    def intact(self):return self.pin==self.seal()and len(self.words)==2 and all(len(x)==4*self.width for x in self.words)
    def size(self):return sum(map(len,self.words))+160
    def row(self,i):return np.frombuffer(self.words[i],'<i4')
def factor(layout,pairs):
    G=layout.gram(pairs);cond=condition(G,layout.width);invs=tuple(mod_inverse(G,p)for p in PRIMES);f=Factor(layout,invs,cond,b'');return Factor(layout,invs,cond,f.seal())
def dual(f,j):
    l=f.layout;require(type(j)is int and 0<=j<l.r and f.intact(),'bounded certified selected row');e=np.zeros(l.r,dtype=np.int64);e[j]=1;words=[]
    for i,p in enumerate(PRIMES):
        # G is symmetric, so inverse row is also the required inverse column.
        u=f.matrix(i)[j].astype(np.int64);v=l.forward_int(u)%p
        require(np.array_equal(l.adjoint_int(v.astype(np.int64))%p,e),'exact selective B^T dual certificate');words.append(v.astype('<i4').tobytes())
    d=Dual(l.signature,l.width,j,tuple(words),b'');return Dual(d.layout_sig,d.width,d.index,d.words,d.seal())
class SelectiveCache:
    def __init__(self,budget,mode='adjoint',work=32<<20):
        require(type(budget)is int and 0<=budget<=2<<20 and mode in ('adjoint','dual')and type(work)is int and 0<work<=32<<20,'bounded selective geometry cache');self.budget=budget;self.mode=mode;self.work=work;self.factor_budget=budget if mode=='adjoint'else 0;self.dual_budget=budget-self.factor_budget;self.factors=OrderedDict();self.duals=OrderedDict();self.factor_bytes=0;self.dual_bytes=0;self.stats=Counter()
    def clear(self):self.factors.clear();self.duals.clear();self.factor_bytes=self.dual_bytes=0
    def _record(self):self.stats['peak_bytes']=max(self.stats['peak_bytes'],self.factor_bytes+self.dual_bytes)
    def get_factor(self,l,pairs):
        k=l.signature;old=self.factors.pop(k,None)
        if old is not None:
            if type(old)is Factor and old.layout.pin()==l.pin()and old.intact():self.factors[k]=old;self.stats['factor_hit']+=1;return old
            self.factor_bytes-=old.size();self.stats['factor_invalid']+=1
        work=8*(12*l.r*l.r+8*l.r*l.width+12*len(l.keys)*l.width)+4096;self.stats['peak_work']=max(self.stats['peak_work'],work);require(work<=self.work,'selective modular workspace cap')
        t=perf_counter_ns()
        try:f=factor(l,pairs)
        except (ValueError,np.linalg.LinAlgError):self.stats['factor_refused']+=1;raise
        finally:self.stats['factor_ns']+=perf_counter_ns()-t
        self.stats['factor_build']+=1;size=f.size()
        if size<=self.factor_budget:
            while self.factor_bytes+size>self.factor_budget:self.factor_bytes-=self.factors.popitem(last=False)[1].size();self.stats['factor_evict']+=1
            self.factors[k]=f;self.factor_bytes+=size;self._record()
        else:self.stats['factor_uncached']+=1
        return f
    def get_duals(self,l,coords,pairs):
        rows={};missing=[]
        for j in coords:
            k=(l.signature,j);old=self.duals.pop(k,None)
            if old is not None:
                if type(old)is Dual and old.layout_sig==l.signature and old.width==l.width and old.index==j and old.intact():self.duals[k]=old;rows[j]=old;self.stats['dual_hit']+=1;continue
                self.dual_bytes-=old.size();self.stats['dual_invalid']+=1
            missing.append(j)
        if missing:
            f=self.get_factor(l,pairs);t=perf_counter_ns()
            for j in missing:
                d=dual(f,j);rows[j]=d;self.stats['dual_build']+=1;size=d.size()
                if size<=self.dual_budget:
                    while self.dual_bytes+size>self.dual_budget:self.dual_bytes-=self.duals.popitem(last=False)[1].size();self.stats['dual_evict']+=1
                    self.duals[(l.signature,j)]=d;self.dual_bytes+=size;self._record()
                else:self.stats['dual_uncached']+=1
            self.stats['dual_ns']+=perf_counter_ns()-t
        return tuple(rows[j]for j in coords)
    def solve(self,l,y,coords,pairs):
        require(type(coords)is tuple and 0<len(coords)<=l.r and coords==tuple(sorted(set(coords)))and all(type(j)is int and 0<=j<l.r for j in coords)and type(y)is np.ndarray and y.dtype==np.int64 and y.shape==(l.width,)and np.max(np.abs(y),initial=0)<=2*l.n*Q,'exact selected spectrum/query')
        work=8*(6*len(coords)*max(l.r,l.width)+8*l.r*l.r+8*l.r*l.width)+4096;self.stats['peak_work']=max(self.stats['peak_work'],work);require(work<=self.work,'selected dot workspace cap')
        t=perf_counter_ns();self.stats['solve_attempts']+=1
        try:
            if len(l.keys)==1:
                rhs=l.adjoint_int(y).reshape(-1,2);num=np.column_stack((2*rhs[:,0]-rhs[:,1],2*rhs[:,1]-rhs[:,0])).ravel()[list(coords)];den=3*l.width;require(not (num%den).any(),'nonintegral singleton residual');x=(num//den).astype(np.int64);require(np.max(np.abs(x),initial=0)<=Q,'singleton exact grid');self.stats['singleton_direct']+=1
                self.stats['verified_selected']+=1;self.stats['selected_coords']+=len(coords);self.stats['all_coords']+=l.r;return x
            if self.mode=='adjoint':
                f=self.get_factor(l,pairs);rhs=l.adjoint_int(y);res=tuple((f.matrix(i)[list(coords)].astype(np.int64)@(rhs%p))%p for i,p in enumerate(PRIMES));self.stats['adjoint_calls']+=1
            else:
                ds=self.get_duals(l,coords,pairs);res=tuple((np.stack([d.row(i)for d in ds]).astype(np.int64)@(y%p))%p for i,p in enumerate(PRIMES));self.stats['direct_dual_calls']+=1
            x=signed_crt(*res);self.stats['verified_selected']+=1;self.stats['selected_coords']+=len(coords);self.stats['all_coords']+=l.r;return x
        except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):self.stats['solve_refused']+=1;raise
        finally:self.stats['solve_ns']+=perf_counter_ns()-t
    def accounting(self):return dict(self.stats,budget=self.budget,factor_budget=self.factor_budget,dual_budget=self.dual_budget,factor_bytes=self.factor_bytes,dual_bytes=self.dual_bytes,bytes=self.factor_bytes+self.dual_bytes,factors=len(self.factors),duals=len(self.duals),work=self.work,mode=self.mode)
