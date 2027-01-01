"""Fit-only sparse conditional law models; rank/degree selection on calibration.

All predict a scalar transition mixture coefficient, not a stored fact.
No missing target tensors are filled using held observations.
"""
from dataclasses import dataclass
from time import perf_counter
import itertools
import numpy as np
from ..hkb.contract import encode,require
from ..purple_hkb_compact_issuance_jan01.accounting import heap

SHAPE=(4,4,4,4,4,2)
BYTE_CAP=4096
WORK_CAP=30_000_000  # common deterministic LS-equivalent work ceiling per family
CAL_MAE=.008
CAL_MAX=.035
CENTER=.5
FAMILIES=("tt","cp","matrix","rule","memo")

def rank_dims(shape,r):
    return [1]+[min(r,int(np.prod(shape[:i])),int(np.prod(shape[i:]))) for i in range(1,len(shape))]+[1]
def tt_shapes(shape,r):
    ranks=rank_dims(shape,r);return [(ranks[i],n,ranks[i+1])for i,n in enumerate(shape)]
def tt_forward(cores,x):
    z=np.ones((len(x),1))
    for i,c in enumerate(cores):z=np.einsum("ma,amb->mb",z,c[:,x[:,i],:])
    return z[:,0]
def cp_forward(factors,x):
    z=np.ones((len(x),factors[0].shape[1]))
    for i,f in enumerate(factors):z*=f[x[:,i]]
    return z.sum(1)
def matrix_split(shape):return min(range(1,len(shape)),key=lambda i:int(np.prod(shape[:i]))+int(np.prod(shape[i:])))
def matrix_sizes(shape):
    s=matrix_split(shape);return int(np.prod(shape[:s])),int(np.prod(shape[s:]))
def matrix_indices(x,shape):
    s=matrix_split(shape);return np.ravel_multi_index(x[:,:s].T,shape[:s]),np.ravel_multi_index(x[:,s:].T,shape[s:])
def matrix_forward(factors,x,shape):
    a,b=matrix_indices(x,shape);return (factors[0][a]*factors[1][b]).sum(1)
def design(x,shape,degree):
    cols=[np.ones(len(x))]
    for i,n in enumerate(shape):
        cols.extend((x[:,i]==j).astype(float)for j in range(1,n))
    if degree>=2:
        for i,j in itertools.combinations(range(len(shape)),2):
            cols.extend(((x[:,i]==a)&(x[:,j]==b)).astype(float)for a in range(1,shape[i])for b in range(1,shape[j]))
    return np.column_stack(cols)

def solve(A,y,ridge=1e-8):
    if not len(A):return np.zeros(A.shape[1])
    # Small ridge avoids undefined rank-deficient per-category updates.
    return np.linalg.solve(A.T@A+ridge*np.eye(A.shape[1]),A.T@y)

def tt_sweep(cores,x,y,forward=True):
    d=len(cores);m=len(x)
    for k in (range(d) if forward else reversed(range(d))):
        l=np.ones((m,1));r=np.ones((m,1))
        for i in range(k):l=np.einsum("ma,amb->mb",l,cores[i][:,x[:,i],:])
        for i in range(d-1,k,-1):r=np.einsum("amb,mb->ma",cores[i][:,x[:,i],:],r)
        c=cores[k];A=np.einsum("ma,mb->mab",l,r).reshape(m,-1)
        for j in range(c.shape[1]):
            mask=x[:,k]==j;c[:,j,:]=solve(A[mask],y[mask]).reshape(c.shape[0],c.shape[2])
        # Exact QR gauge changes preserve the already fitted model, avoid
        # growing one core while shrinking another.
        if forward and k<d-1:
            Q,R=np.linalg.qr(c.reshape(-1,c.shape[2]),mode="reduced")
            cores[k]=Q.reshape(c.shape);cores[k+1]=np.einsum("ab,bnc->anc",R,cores[k+1])
        elif not forward and k>0:
            Q,R=np.linalg.qr(c.reshape(c.shape[0],-1).T,mode="reduced")
            cores[k]=Q.T.reshape(c.shape);cores[k-1]=np.einsum("anb,bc->anc",cores[k-1],R.T)

def fit_tt(x,y,shape,rank,rng,sweeps,initial=None):
    cores=[c.copy()for c in initial] if initial is not None else [rng.normal(0,.5,size=s)for s in tt_shapes(shape,rank)]
    for k in range(sweeps):
        tt_sweep(cores,x,y,True);tt_sweep(cores,x,y,False)
        if np.max(np.abs(tt_forward(cores,x)-y))<1e-7:break
    return cores,k+1

def fit_cp(x,y,shape,rank,rng,sweeps,initial=None):
    fs=[c.copy()for c in initial] if initial is not None else [rng.normal(0,.5,size=(n,rank))for n in shape]
    for k in range(sweeps):
        for i,f in enumerate(fs):
            A=np.ones((len(x),rank))
            for j,g in enumerate(fs):
                if j!=i:A*=g[x[:,j]]
            for v in range(len(f)):
                mask=x[:,i]==v;f[v]=solve(A[mask],y[mask])
        # Balance each column without modifying products.
        norms=np.stack([np.maximum(np.linalg.norm(f,axis=0),1e-10)for f in fs])
        scale=np.exp(np.log(norms).mean(0))
        for f,norm in zip(fs,norms):f*=scale/norm
        if not all(np.isfinite(f).all() for f in fs):break
        if np.max(np.abs(cp_forward(fs,x)-y))<1e-7:break
    return fs,k+1

def fit_matrix(x,y,shape,rank,rng,sweeps,initial=None):
    a,b=matrix_indices(x,shape);na,nb=matrix_sizes(shape)
    fs=[c.copy()for c in initial] if initial is not None else [rng.normal(0,.5,(na,rank)),rng.normal(0,.5,(nb,rank))]
    for k in range(sweeps):
        for i,(ids,other) in enumerate(((a,b),(b,a))):
            for j in range(len(fs[i])):
                mask=ids==j;fs[i][j]=solve(fs[1-i][other[mask]],y[mask])
        n0=np.maximum(np.linalg.norm(fs[0],axis=0),1e-10);n1=np.maximum(np.linalg.norm(fs[1],axis=0),1e-10)
        fs[0]*=np.sqrt(n1/n0);fs[1]*=np.sqrt(n0/n1)
        if np.max(np.abs(matrix_forward(fs,x,shape)-y))<1e-7:break
    return fs,k+1

@dataclass(frozen=True,slots=True)
class Spec:
    family:str
    shape:tuple
    rank:int
    blobs:tuple
    def arrays(self):
        if self.family=="tt":shapes=tt_shapes(self.shape,self.rank)
        elif self.family=="cp":shapes=[(n,self.rank)for n in self.shape]
        elif self.family=="matrix":shapes=[(n,self.rank)for n in matrix_sizes(self.shape)]
        else:return [np.frombuffer(self.blobs[0],dtype="<f8")]
        return [np.frombuffer(b,dtype="<f8").reshape(s)for b,s in zip(self.blobs,shapes)]
    def packed(self):return encode([self.family,self.shape,self.rank,[len(x)for x in self.blobs]])+b"".join(self.blobs)
    def predict(self,x):
        x=np.asarray(x,dtype=int)
        require(x.ndim==2 and x.shape[1]==len(self.shape) and np.all(x>=0) and np.all(x<self.shape),"declared axes")
        if self.family=="tt":return CENTER+tt_forward(self.arrays(),x)
        if self.family=="cp":return CENTER+cp_forward(self.arrays(),x)
        if self.family=="matrix":return CENTER+matrix_forward(self.arrays(),x,self.shape)
        if self.family=="rule":return CENTER+design(x,self.shape,self.rank)@self.arrays()[0]
        if self.family=="memo":
            keys=np.frombuffer(self.blobs[0],dtype="<u1").reshape(-1,len(self.shape));y=np.frombuffer(self.blobs[1],dtype="<f8")
            # Exact sparse lookup, otherwise strongest simple Hamming-nearest
            # interpolation within the memo, not returned as a fact.
            out=[]
            for row in x:
                dist=np.count_nonzero(keys!=row,axis=1)
                out.append(y[dist==dist.min()].mean() if len(dist) else np.nan)
            return np.asarray(out)
        raise ValueError("model family")
def freeze(fam,rank,values,shape=SHAPE):
    return Spec(fam,tuple(shape),rank,tuple(np.asarray(v,dtype="<f8").tobytes()for v in values))
def errors(spec,x,y):
    pred=spec.predict(x);err=np.abs(pred-y)
    if not np.all(np.isfinite(pred)) or np.any(pred<0) or np.any(pred>1):return float("inf"),float("inf")
    return float(err.mean()),float(err.max())
def fit_cost(fam,rank,shape,m):
    if fam=="tt":
        s=tt_shapes(shape,rank);return 2*m*sum((a*b)**2 for a,_,b in s)
    if fam=="cp":return m*len(shape)*rank**2
    if fam=="matrix":return 2*m*rank**2
    return 0
def spec_bytes(spec,metadata=512):
    return max(heap(spec)+metadata,len(spec.packed())+metadata)
def select(fam,fit_x,fit_y,cal_x,cal_y,seed,shape=SHAPE,byte_cap=BYTE_CAP,work_cap=WORK_CAP,warm=None):
    """No held arguments. Budget counts all attempted fits and calibration."""
    start=perf_counter();attempts=[];work=0;best=None;mae=float("inf");worst=float("inf")
    def consider(spec,used,fit_steps):
        nonlocal best,mae,worst
        if spec_bytes(spec)>byte_cap:return
        a,b=errors(spec,cal_x,cal_y);attempts.append(dict(rank=spec.rank,cal_mae=a if np.isfinite(a)else None,
            cal_max=b if np.isfinite(b)else None,steps=fit_steps,work=used,bytes=spec_bytes(spec)))
        passes=a<=CAL_MAE and b<=CAL_MAX
        best_pass=mae<=CAL_MAE and worst<=CAL_MAX
        if best is None or (passes and not best_pass) or (passes==best_pass and (a,b)<(mae,worst)):
            best,mae,worst=spec,a,b
    if fam=="rule":
        for degree in (1,2):
            A=design(fit_x,shape,degree);used=len(A)*A.shape[1]**2
            if work+used>work_cap:break
            coef=solve(A,fit_y-CENTER);work+=used;consider(freeze(fam,degree,[coef],shape),used,1)
    elif fam=="memo":
        n=len(fit_x)
        while n:
            spec=Spec(fam,tuple(shape),0,(np.asarray(fit_x[:n],dtype="<u1").tobytes(),np.asarray(fit_y[:n],dtype="<f8").tobytes()))
            if spec_bytes(spec)<=byte_cap:break
            n-=1
        if n:consider(spec,0,0)
    else:
        ranks=(1,2,3,4,6) if fam=="tt" else ((1,2,3,4,6,8,12,16) if fam=="cp" else (1,2,3,4,6,8,12))
        funcs={"tt":fit_tt,"cp":fit_cp,"matrix":fit_matrix}
        eligible=[]
        for rank in ranks:
            if fam=="tt":dummy=[np.zeros(s)for s in tt_shapes(shape,rank)]
            elif fam=="cp":dummy=[np.zeros((n,rank))for n in shape]
            else:dummy=[np.zeros((n,rank))for n in matrix_sizes(shape)]
            if spec_bytes(freeze(fam,rank,dummy,shape))<=byte_cap:eligible.append(rank)
        remaining=2*len(eligible)
        for rank in eligible:
            cost=fit_cost(fam,rank,shape,len(fit_x))
            for restart in range(2):
                allowance=(work_cap-work)//max(remaining,1);remaining-=1
                count=min(60,allowance//max(cost,1))
                if count<2:continue
                rng=np.random.default_rng(seed+1009*rank+7919*restart)
                try:
                    initial=warm.arrays() if restart==0 and warm is not None and warm.family==fam and warm.rank==rank else None
                    values,steps=funcs[fam](fit_x,fit_y-CENTER,shape,rank,rng,count,initial)
                    used=steps*cost;work+=used
                    consider(freeze(fam,rank,values,shape),used,steps)
                    if attempts:attempts[-1]['warm_start']=initial is not None
                except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                    work+=count*cost
            # Reserve budget for later feasible ranks; exact cal may finish.
            if mae<=CAL_MAE and worst<=CAL_MAX and mae<1e-5:break
    metric=dict(family=fam,rank=best.rank if best else None,cal_mae=mae if np.isfinite(mae)else None,
                cal_max=worst if np.isfinite(worst)else None,admitted=bool(best and mae<=CAL_MAE and worst<=CAL_MAX),
                param_bytes=spec_bytes(best)if best else 0,work=int(work),ms=(perf_counter()-start)*1000,attempts=attempts)
    return best,metric
