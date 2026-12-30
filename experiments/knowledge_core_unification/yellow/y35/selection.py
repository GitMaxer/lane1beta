"""Detached interference-aware source rehearsal ranking, no native write."""
import numpy as np
def require(v,m):
    if not v:raise ValueError(m)
def margins(S,y):
    S=S.copy();correct=S[np.arange(len(y)),y].copy();S[np.arange(len(y)),y]=-np.inf
    return correct-S.max(axis=1)
def utility(S,y,start,penalty=4.):
    m=margins(S,y)
    # Loss reduction with explicit protection of positive observed margins.
    floor=np.clip(start,0.,.05)
    return float(-np.logaddexp(0.,-m).sum()-penalty*np.maximum(floor-m,0.)[start>0].sum())
def choose(sources,S,y,delta,contexts,quota=6,penalty=4.):
    """Fixed balanced interleaved dose; hypothetical score arrays only.
    delta[j] is expected candidate-column score change at frozen training probes
    from a *previous actual source-local ONSET+STOP* step (not a future guarantee).
    """
    sources=tuple(sources);S=np.asarray(S,np.float64);y=np.asarray(y,dtype=int);delta=np.asarray(delta,np.float64)
    n,k=S.shape
    require(len(sources)==len(set(sources))==n==len(y) and 1<k<=128 and 0<n<=512 and delta.shape==(n,n,k)and np.isfinite(S).all()and np.isfinite(delta).all()and np.all((0<=y)&(y<k)),"bounded finite source probes")
    require(len(contexts)==n and type(quota)is int and quota>0 and np.isfinite(penalty)and penalty>=0,"bounded quotas")
    m=margins(S,y);base=S.copy();chosen=[];receipts=[]
    for _ in range(quota):
        for c in (0,1):
            pool=[i for i in range(n)if contexts[i]==c and i not in chosen]
            require(bool(pool),"current source inventory exhausted")
            i=min(pool,key=lambda i:(-utility(S+delta[i],y,m,penalty),sources[i]))
            u0=utility(S,y,m,penalty);S=S+delta[i];chosen.append(i);receipts.append(dict(source=sources[i],utility_gain=utility(S,y,m,penalty)-u0))
    return dict(chosen=[sources[i]for i in chosen],receipts=receipts,before=m.tolist(),after=margins(S,y).tolist(),objective=utility(S,y,m,penalty)-utility(base,y,m,penalty),execution_permitted=False)
