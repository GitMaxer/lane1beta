"""Incremental Cholesky candidate for exact shared residual Walsh columns.
Every candidate verified against actual exact integer Gram, conservative
rank/condition, immutable factor pin, and existing integer forward decoder.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import hypot,sqrt
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..hkb.superposition import LIMIT
from ..purple_integer_residual_jan01.decoder import Layout,Factor,digest
@dataclass(frozen=True,slots=True)
class Bounds:
    signature:str
    pin:bytes
    low:float
    high:float
    kind:str
    seal:bytes
    def valid(self,f):
        return type(f)is Factor and f.intact()and self.signature==f.layout.signature and self.pin==f.pin and self.kind in('full','incremental')and np.isfinite(self.low)and np.isfinite(self.high)and 0<self.low<=self.high<=LIMIT**2*self.low and self.seal==digest([self.signature,self.pin.hex(),self.low,self.high,self.kind])
def seal_factor(l,L,low,high,kind,direct=False):
    require(np.isfinite(low)and np.isfinite(high)and 0<low<=high<=LIMIT**2*low,'conservative factor condition');cond=float(sqrt(high/low));lower=b''if direct else L[np.tril_indices(l.r)].astype('<f8').tobytes();pin=digest([l.pin().hex(),sha256(lower).hexdigest(),cond,direct]);f=Factor(l,lower,cond,direct,pin);b=Bounds(l.signature,pin,float(low),float(high),kind,digest([l.signature,pin.hex(),float(low),float(high),kind]));require(b.valid(f),'immutable factor bound proof');return f,b

def norm_inf(a):return float(np.max(np.sum(np.abs(a),axis=1),initial=0))
def full(l,G=None):
    if len(l.keys)==1:return seal_factor(l,None,1.,3.,'full',True)
    require(type(G)is np.ndarray and G.dtype==np.int64 and G.shape==(l.r,l.r)and np.array_equal(G,G.T)and np.all(np.diag(G)==2*l.width),'exact new Gram')
    expected=np.kron(np.eye(l.n,dtype=np.int64),np.array([[2,1],[1,2]],dtype=np.int64))*l.width
    if np.array_equal(G,expected):return seal_factor(l,None,1.,3.,'full',True)
    g=G.astype(float)/l.width;eps=1e-10*max(1.,norm_inf(g));ev=np.linalg.eigvalsh(g);low=float(ev[0])-eps;high=float(ev[-1])+eps;require(low>eps and high<=LIMIT**2*low,'full rank/condition refused');L=np.linalg.cholesky(g);res=norm_inf(L@L.T-g);require(np.isfinite(res)and res<=eps and low-res>eps,'full factor residual refused');return seal_factor(l,L,low-res,high+res,'full')

def labels(l):
    require(type(l)is Layout,'exact residual geometry');out=[]
    for key,c in zip(l.keys,l.columns,strict=True):
        trip=np.frombuffer(c,'<u2').reshape(-1,3)
        for a,b,d in trip:
            col=(int(a),int(b),int(d));out.extend(((key,col,0),(key,col,1)))
    require(len(out)==l.r and len(set(out))==len(out),'unique projected columns');return tuple(out)
def overlap(old,new,max_edit=16):
    require(type(old)is Layout and type(new)is Layout and type(max_edit)is int and 1<=max_edit<=32,'bounded geometry comparison')
    if old.seed!=new.seed or old.width!=new.width:return None
    a=labels(old);b=labels(new);sa=set(a);sb=set(b);common=tuple(x for x in a if x in sb);common_new=tuple(x for x in b if x in sa);rem=tuple(i for i,x in enumerate(a)if x not in sb);add=tuple(i for i,x in enumerate(b)if x not in sa)
    if common!=common_new or not 0<len(rem)+len(add)<=max_edit or len(common)<max(8,.75*min(len(a),len(b))):return None
    n=old.width//8;oldsign={k:old.sign_bits[i*n:(i+1)*n]for i,k in enumerate(old.keys)};newsign={k:new.sign_bits[i*n:(i+1)*n]for i,k in enumerate(new.keys)}
    if any(oldsign[k]!=newsign[k]for k in set(old.keys)&set(new.keys)):return None
    return a,b,common,rem,add

def unpack(f):
    l=f.layout
    if f.direct:return np.kron(np.eye(l.n),np.array([[sqrt(2),0],[1/sqrt(2),sqrt(1.5)]]))
    L=np.zeros((l.r,l.r));L[np.tril_indices(l.r)]=np.frombuffer(f.lower,'<f8');require(np.isfinite(L).all()and np.all(np.diag(L)>0),'prior lower triangular bytes');return L

def givens_rows(R,i,j,col):
    a=float(R[i,col]);b=float(R[j,col]);h=hypot(a,b)
    if h==0:return
    c=a/h;s=b/h;u=R[i,col:].copy();v=R[j,col:].copy();R[i,col:]=c*u+s*v;R[j,col:]=-s*u+c*v;R[j,col]=0.
def delete(R,index):
    n=len(R);require(R.shape==(n,n)and 0<=index<n and n>1,'bounded Cholesky delete');x=np.delete(R,index,axis=1)
    for j in range(index,n-1):givens_rows(x,j,j+1,j)
    z=x[:-1,:].copy();require(np.all(np.diag(z)!=0),'rank loss in delete');z[np.diag(z)<0]*=-1;return z

def canonicalize(R,order,wanted):
    order=list(order);wanted=tuple(wanted);n=len(order);require(R.shape==(n,n)and set(order)==set(wanted)and len(set(order))==n,'exact canonical column permutation');swaps=0
    for i,k in enumerate(wanted):
        j=order.index(k,i)
        while j>i:
            R[:,[j-1,j]]=R[:,[j,j-1]];givens_rows(R,j-1,j,j-1);order[j-1],order[j]=order[j],order[j-1];j-=1;swaps+=1
    require(tuple(order)==wanted and np.all(np.diag(R)!=0),'canonical factor permutation');R[np.diag(R)<0]*=-1;return R,swaps

def lower_solve(L,C):
    Y=np.empty_like(C);n=len(L)
    for i in range(0,n,16):
        j=min(n,i+16);Y[i:j]=np.linalg.solve(L[i:j,i:j],C[i:j]-L[i:j,:i]@Y[:i])
    return Y

def upper_solve(U,C):
    Y=np.empty_like(C);n=len(U)
    for j in range(n,0,-16):
        i=max(0,j-16);Y[i:j]=np.linalg.solve(U[i:j,i:j],C[i:j]-U[i:j,j:]@Y[j:])
    return Y

def incremental(old,bound,new,G,match):
    require(type(bound)is Bounds and bound.valid(old)and match==overlap(old.layout,new,32),'prior exact bound and column identity');a,b,common,rem,add=match;require(type(G)is np.ndarray and G.dtype==np.int64 and G.shape==(new.r,new.r)and np.array_equal(G,G.T)and np.all(np.diag(G)==2*new.width),'exact candidate Gram');g=G.astype(float)/new.width;eps=1e-10*max(1.,norm_inf(g));R=unpack(old).T.copy()
    for j in reversed(rem):R=delete(R,j)
    common_ix=tuple(b.index(x)for x in common);L=R.T;shared=g[np.ix_(common_ix,common_ix)];res_s=norm_inf(L@L.T-shared);require(np.isfinite(res_s)and res_s<=eps,'shared principal factor certificate')
    # Cauchy interlacing from exact prior column identity; conservative
    # perturbation bounds for floating Givens deletions.
    low=float(bound.low-res_s-eps);high=float(bound.high+res_s+eps);require(low>eps,'deleted principal rank bound')
    ordered=common
    if add:
        C=g[np.ix_(common_ix,add)];D=g[np.ix_(add,add)];Y=lower_solve(L,C);S=D-Y.T@Y;S=(S+S.T)*.5;ev=np.linalg.eigvalsh(S);tiny=1e-10*max(1.,norm_inf(S));require(float(ev[0])>tiny,'append Schur rank bound');Z=np.linalg.cholesky(S);res_z=norm_inf(Z@Z.T-S);require(np.isfinite(res_z)and res_z<=tiny,'append small Cholesky residual');loz=float(ev[0])-tiny-res_z;hiz=float(ev[-1])+tiny+res_z;require(loz>tiny,'append Schur spectrum')
        # Lnew = K diag(Lshared,Z), K=[[I,0],[Y.T Lshared^-1,I]].
        # ||K||,||K^-1|| <=1+||Y||_F/sqrt(lambda_min(Lshared Lshared.T)).
        # This is deliberately conservative; final exact Gram residual also
        # covers all Givens/permutation/roundoff. No guessed condition.
        Wt=upper_solve(L.T,Y);wr=float(np.linalg.norm(L.T@Wt-Y,'fro'));wn=float(np.linalg.norm(Wt,'fro'))+wr/sqrt(low)+1e-12;shear=.5*(sqrt(wn*wn+4.)+wn);shear*=1.+1e-12;lo=min(low,loz)/(shear*shear);hi=max(high,hiz)*(shear*shear);low=lo;high=hi;block=np.zeros((new.r,new.r));m=len(common);block[:m,:m]=L;block[m:,:m]=Y.T;block[m:,m:]=Z;R=block.T;ordered=common+tuple(b[j]for j in add)
    R,swaps=canonicalize(R,ordered,b);L=np.tril(R.T);res=norm_inf(L@L.T-g);require(np.isfinite(res)and res<=eps,'exact updated Gram residual refused');lo=low-res-eps;hi=high+res+eps;refresh=0;refresh_ns=0
    if lo<=eps or hi>LIMIT**2*lo:
        # Conservative structural bound can become loose across repeated
        # appends; refresh only the full exact current spectrum, retain
        # independently verified incremental triangular candidate.
        t=perf_counter_ns();ev=np.linalg.eigvalsh(g);lo=float(ev[0])-eps-res;hi=float(ev[-1])+eps+res;refresh_ns=perf_counter_ns()-t;refresh=1;require(lo>eps and hi<=LIMIT**2*lo,'refreshed current condition refused')
    f,proof=seal_factor(new,L,lo,hi,'incremental');return f,proof,dict(removed=len(rem),added=len(add),swaps=swaps,residual=res,condition=f.condition,condition_refresh=refresh,condition_refresh_ns=refresh_ns)
