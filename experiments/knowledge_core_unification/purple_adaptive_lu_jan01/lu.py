"""Exact selected modular LU rows; no full inverse retained or constructed.
Each selected row is independently certified G u=e_j and actual implicit
Walsh Bᵀ(Bu)=e_j modulo both fixed primes. Cache geometry rows only.
"""
from collections import Counter,OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require,encode
from ..purple_integer_residual_jan01.decoder import Layout,Q
from ..purple_selective_integer_jan01.modular import PRIMES,MAX_R,signed_crt,condition

def H(x):return sha256(encode(x)).digest()
def selected_lu(G,p,coords):
    require(type(G)is np.ndarray and G.dtype==np.int64 and G.ndim==2 and G.shape[0]==G.shape[1]and 0<len(G)<=MAX_R and p in PRIMES and type(coords)is tuple and 0<len(coords)<=len(G)and coords==tuple(sorted(set(coords)))and all(type(j)is int and 0<=j<len(G)for j in coords),'bounded exact selected modular LU')
    n=len(G);A=G%p;perm=np.arange(n,dtype=np.int64)
    for i in range(n):
        found=np.flatnonzero(A[i:,i]);require(len(found)>0,'singular modular LU');j=i+int(found[0])
        if j!=i:A[[i,j]]=A[[j,i]];perm[[i,j]]=perm[[j,i]]
        if i+1<n:
            v=A[i+1:,i]*pow(int(A[i,i]),-1,p)%p;A[i+1:,i]=v;A[i+1:,i+1:]=(A[i+1:,i+1:]-v[:,None]*A[i,i+1:][None,:])%p
    E=(np.arange(n)[:,None]==np.array(coords)[None,:]).astype(np.int64);R=E[perm].copy()
    for i in range(n):
        if i:R[i]=(R[i]-A[i,:i]@R[:i])%p
    for i in range(n-1,-1,-1):
        v=R[i]-(A[i,i+1:]@R[i+1:]if i+1<n else 0);R[i]=(v%p)*pow(int(A[i,i]),-1,p)%p
    require(np.array_equal(((G%p)@R)%p,E),'selected modular LU equation certificate')
    return R.T.astype('<i4')
@dataclass(frozen=True,slots=True)
class Row:
    layout_sig:str
    r:int
    index:int
    words:tuple
    pin:bytes
    def seal(self):return H([self.layout_sig,self.r,self.index,PRIMES,[sha256(x).hexdigest()for x in self.words]])
    def intact(self):return self.pin==self.seal()and len(self.words)==2 and all(len(x)==4*self.r for x in self.words)
    def size(self):return sum(map(len,self.words))+512
    def values(self,i):return np.frombuffer(self.words[i],'<i4')

def row_bytes(r):return 8*r+512
class RowCache:
    def __init__(self,budget,work=32<<20):
        require(type(budget)is int and 0<=budget<=2<<20 and type(work)is int and 0<work<=32<<20,'bounded selected row cache');self.budget=budget;self.work=work;self.rows=OrderedDict();self.bytes=0;self.stats=Counter()
    def clear(self):self.rows.clear();self.bytes=0
    def hits(self,l,coords):
        return sum(type(d)is Row and d.layout_sig==l.signature and d.r==l.r and d.index==j and d.intact()for j in coords for d in [self.rows.get((l.signature,j))])
    def get(self,l,coords,pairs):
        out={};missing=[]
        for j in coords:
            k=(l.signature,j);d=self.rows.pop(k,None)
            if d is not None:
                if type(d)is Row and d.layout_sig==l.signature and d.r==l.r and d.index==j and d.intact():self.rows[k]=d;out[j]=d;self.stats['hits']+=1;continue
                self.bytes-=d.size();self.stats['invalid']+=1
            missing.append(j)
        if missing:
            work=8*(8*l.r*l.r+8*l.r*len(missing)+8*l.r*l.width+12*len(l.keys)*l.width)+4096;self.stats['peak_work']=max(self.stats['peak_work'],work);require(work<=self.work,'selected LU workspace cap');t=perf_counter_ns()
            try:
                G=l.gram(pairs);cond=condition(G,l.width);mt=tuple(selected_lu(G,p,tuple(missing))for p in PRIMES);self.stats['max_condition']=max(self.stats['max_condition'],cond);self.stats['lu_build']+=1
                for k,j in enumerate(missing):
                    e=np.zeros(l.r,dtype=np.int64);e[j]=1;words=[]
                    for i,p in enumerate(PRIMES):
                        u=mt[i][k].astype(np.int64);v=l.forward_int(u)%p;require(np.array_equal(l.adjoint_int(v.astype(np.int64))%p,e),'actual selected Walsh dual equation certificate');words.append(u.astype('<i4').tobytes())
                    z=Row(l.signature,l.r,j,tuple(words),b'');z=Row(z.layout_sig,z.r,z.index,z.words,z.seal());out[j]=z;self.stats['row_build']+=1;size=z.size()
                    if size<=self.budget:
                        while self.bytes+size>self.budget:self.bytes-=self.rows.popitem(last=False)[1].size();self.stats['evict']+=1
                        self.rows[(l.signature,j)]=z;self.bytes+=size;self.stats['peak_bytes']=max(self.stats['peak_bytes'],self.bytes)
                    else:self.stats['row_uncached']+=1
            except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):self.stats['lu_refused']+=1;raise
            finally:self.stats['lu_ns']+=perf_counter_ns()-t
        return tuple(out[j]for j in coords)
    def solve(self,l,y,coords,pairs):
        require(type(coords)is tuple and 0<len(coords)<=l.r and coords==tuple(sorted(set(coords)))and all(type(j)is int and 0<=j<l.r for j in coords)and type(y)is np.ndarray and y.dtype==np.int64 and y.shape==(l.width,)and np.max(np.abs(y),initial=0)<=2*l.n*Q,'exact selected spectrum/query')
        t=perf_counter_ns();self.stats['solve_attempts']+=1
        try:
            rhs=l.adjoint_int(y)
            if len(l.keys)==1:
                v=rhs.reshape(-1,2);num=np.column_stack((2*v[:,0]-v[:,1],2*v[:,1]-v[:,0])).ravel()[list(coords)];den=3*l.width;require(not (num%den).any(),'nonintegral singleton residual');x=(num//den).astype(np.int64);require(np.max(np.abs(x),initial=0)<=Q,'singleton grid');self.stats['singleton_direct']+=1
            else:
                rows=self.get(l,coords,pairs);res=tuple((np.stack([r.values(i)for r in rows]).astype(np.int64)@(rhs%p))%p for i,p in enumerate(PRIMES));x=signed_crt(*res)
            self.stats['verified_selected']+=1;self.stats['selected_coords']+=len(coords);self.stats['all_coords']+=l.r;return x
        except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):self.stats['solve_refused']+=1;raise
        finally:self.stats['solve_ns']+=perf_counter_ns()-t
    def accounting(self):return dict(self.stats,budget=self.budget,bytes=self.bytes,rows=len(self.rows),work=self.work)
