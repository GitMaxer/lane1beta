"""M419: conservative observed sparse role operator, one local substitution.
The canonical address and HMT coordinate space remain unchanged. A fitted
posterior suggests removal/addition; independent source panels can veto.
No token IDs, labels, output decoder or weights enter the numerical operator.
The calling experiment supplies an already observed role and source splits.
"""
from dataclasses import dataclass
import numpy as np
N,K=256,5

def _rows(x):
    p=np.asarray(x)
    if p.ndim!=2 or p.shape[1]!=K or p.dtype.kind not in 'iu' or np.any((p<0)|(p>=N)):raise ValueError('canonical [n,5] local address required')
    p=np.sort(p,axis=1).astype(np.int64)
    if np.any(np.diff(p,axis=1)==0):raise ValueError('duplicate active bin')
    return p

def _binary(x):
    x=_rows(x);out=np.zeros((len(x),N),dtype=np.float64);np.put_along_axis(out,x,1.,axis=1);return out

def logit(p):return np.log(p)-np.log1p(-p)
@dataclass(frozen=True)
class ResidualModel:
    prior: np.ndarray
    conditional_delta: np.ndarray
    source_count: int
    def scores(self,bins):
        x=_rows(bins);return self.prior+np.mean(self.conditional_delta[x],axis=1)

def fit_model(before,after,*,shrinkage=16.,population_only=False):
    x,y=_binary(before),_binary(after)
    if x.shape!=y.shape or len(x)<2 or not np.isfinite(shrinkage) or shrinkage<=0:raise ValueError('paired observations and fixed positive shrinkage required')
    prior=(y.sum(0)+.5)/(len(y)+1.);cond=(x.T@y+shrinkage*prior)/(x.sum(0)[:,None]+shrinkage)
    p=logit(prior);d=logit(cond)-p
    if population_only:d=np.zeros_like(d)
    p.setflags(write=False);d.setflags(write=False);return ResidualModel(p,d,len(x))

def candidate(model,before):
    a=_rows(before);s=model.scores(a);inside=np.take_along_axis(s,a,axis=-1);drop=inside.argmin(-1);old=inside[np.arange(len(a)),drop]
    s=s.copy();np.put_along_axis(s,a,-np.inf,axis=-1);add=s.argmax(-1);adv=s[np.arange(len(a)),add]-old
    b=a.copy();b[np.arange(len(a)),drop]=add;return np.sort(b,axis=1),adv

def overlaps(x,y):
    a,b=_rows(x),_rows(y);return np.sum(a[:,:,None]==b[:,None,:],axis=(1,2))

def assess(before,after,pred,adv,threshold):
    before,after,pred=map(_rows,(before,after,pred));active=np.asarray(adv)>threshold;actual=np.where(active[:,None],pred,before);old=overlaps(before,after);new=overlaps(actual,after)
    return dict(n=len(old),old=int(old.sum()),new=int(new.sum()),gain=int((new>old).sum()),loss=int((new<old).sum()),swaps=int(active.sum()),exact=int((new==K).sum()),old_exact=int((old==K).sum()))
@dataclass(frozen=True)
class ResidualPolicy:
    reason:str
    threshold:float
    fit_gain:int=0
    cal_gain:int=0
    cal_loss:int=0

def qualify(model,fit_gate,cal_gate):
    # Gate-FIT selects threshold; separate CAL can only veto; no trial
    # chooses a bin with access to the held observed target address.
    a,b=fit_gate;c,d=cal_gate
    if min(len(a),len(c))<8:return ResidualPolicy('insufficient',float('inf'))
    p,z=candidate(model,a);q,t=candidate(model,c);best=None
    for threshold in (0.,.25,.5,1.,2.,3.,4.,6.,8.):
        k=assess(a,b,p,z,threshold)
        if k['gain']<2 or k['loss']:continue
        rank=(k['gain'],-k['swaps'],threshold)
        if best is None or rank>best[0]:best=(rank,threshold)
    if best is None:return ResidualPolicy('no_fit_gate',float('inf'))
    rank,threshold=best;k=assess(c,d,q,t,threshold)
    return ResidualPolicy('qualified'if k['gain']>=1 and k['loss']==0 else 'cal_rejected',threshold,rank[0],k['gain'],k['loss'])

def predict(model,policy,before):
    a=_rows(before);p,z=candidate(model,a);return np.where((z>policy.threshold)[:,None],p,a)if policy.reason=='qualified'else a.copy()
