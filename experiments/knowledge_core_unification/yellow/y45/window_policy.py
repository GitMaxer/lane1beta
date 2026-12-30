"""Experimental, detached priority mixture on native contiguous SWR windows."""
import numpy as np
from selection import margins,utility,require
def average_rank(v):
    v=np.asarray(v,np.float64);require(v.ndim==1 and len(v)>0 and np.isfinite(v).all(),"finite native window utility")
    result=np.empty(len(v),np.float64);order=np.argsort(v,kind="stable");i=0
    while i<len(v):
        j=i+1
        while j<len(v)and v[order[j]]==v[order[i]]:j+=1
        result[order[i:j]]=1.+(i+j-1)/2.
        i=j
    return result
def propose(native,windows,sources,S,y,delta,risk,mode,mixture=.5):
    """Native seed support/trajectory size unchanged; no RNG, execution, or source permission."""
    p=np.asarray(native,np.float64);S=np.asarray(S,np.float64);delta=np.asarray(delta,np.float64);y=np.asarray(y,dtype=int);n,k=S.shape
    require(len(p)==len(windows)>0 and np.isfinite(p).all()and np.all(p>=0)and p.sum()>0 and 0<=mixture<1,"valid native seed priority")
    require(len(sources)==len(set(sources))==n==len(y) and delta.shape==(n,n,k) and len(risk)==n and np.isfinite(S).all()and np.isfinite(delta).all()and np.all(np.isfinite(risk))and np.all(np.asarray(risk)>=0)and mode in ("native","risk","benefit"),"bounded source geometry")
    p=p/p.sum();lookup={s:i for i,s in enumerate(sources)};m=margins(S,y);base=utility(S,y,m);vals=[];qualified=[]
    for w in windows:
        require(type(w)in (list,tuple)and 0<len(w)<=512,"actual native contiguous window")
        idx=[lookup[v]for v in w if v in lookup];require(len(idx)==len(set(idx)),"distinct actual source rows within native window")
        qualified.append(len(idx))
        if mode=="risk":v=sum(float(risk[j])for j in idx)/len(w)
        else:v=utility(S+sum((delta[j]for j in idx),np.zeros_like(S)),y,m)-base
        vals.append(float(v))
    # No actual qualified sources in a window: it receives no proposed extra mass.
    weights=average_rank(vals)*p*np.asarray(qualified,dtype=np.float64)/np.array([len(w)for w in windows])
    result=p if mode=="native"or weights.sum()==0 else (1-mixture)*p+mixture*weights/weights.sum()
    return dict(probabilities=(result/result.sum()).tolist(),utilities=vals,qualified=qualified,execution_permitted=False)
