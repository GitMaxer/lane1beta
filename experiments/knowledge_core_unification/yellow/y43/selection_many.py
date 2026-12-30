"""Fixed balanced replay selection over arbitrary prior context inventory."""
import numpy as np
from selection import margins,utility,require
def choose_many(sources,S,y,delta,contexts,prior,quota,penalty=4.,eligible=None):
    sources=tuple(sources);S=np.array(S,np.float64);y=np.asarray(y,dtype=int);delta=np.asarray(delta,np.float64);prior=tuple(prior)
    n,k=S.shape
    require(len(sources)==len(set(sources))==n==len(y)==len(contexts) and 1<k<=128 and 0<n<=512 and delta.shape==(n,n,k)and np.isfinite(S).all()and np.isfinite(delta).all()and np.all((0<=y)&(y<k)),"bounded finite source probes")
    require(len(set(prior))==len(prior)>0 and all(c in contexts for c in prior)and type(quota)is int and quota>0 and quota*len(prior)==12,"exact fixed balanced dose")
    allow=set(sources) if eligible is None else set(eligible)
    require(allow<=set(sources),"eligible actual source inventory only")
    m=margins(S,y);base=S.copy();chosen=[];receipts=[]
    for _ in range(quota):
        for c in prior:
            pool=[i for i in range(n)if contexts[i]==c and i not in chosen and sources[i]in allow]
            require(bool(pool),"current source inventory exhausted")
            i=min(pool,key=lambda i:(-utility(S+delta[i],y,m,penalty),sources[i]))
            u0=utility(S,y,m,penalty);S=S+delta[i];chosen.append(i);receipts.append(dict(source=sources[i],utility_gain=utility(S,y,m,penalty)-u0))
    return dict(chosen=[sources[i]for i in chosen],receipts=receipts,before=m.tolist(),after=margins(S,y).tolist(),objective=utility(S,y,m,penalty)-utility(base,y,m,penalty),execution_permitted=False)
