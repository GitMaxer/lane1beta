"""Full-rival frozen utility screening of local rank-two updates."""
import numpy as np
def req(v,m):
    if not v:raise ValueError(m)
def margins(S,y):
    # Avoid mutation of caller and avoid full copied masked matrix.
    I=np.arange(len(y));v=S[I,y].copy();S[I,y]=-np.inf
    try:return v-S.max(axis=1)
    finally:S[I,y]=v
def utility(m,base,penalty):
    return float(-np.logaddexp(0.,-m).sum()-penalty*np.maximum(np.minimum(base,.05)-m,0.)[base>0].sum())
def choose(sources,S,y,coef,error,contexts,prior,quota,shortlist,penalty=4.,screen=True):
    """S at one frozen source panel; delta[j,i,k] = coef[j,i,:] @ error[j,:,k].
    error includes the actual softmax tails; coefficient signs may vary.
    Floating checks are FP64 with conservative scaled numerical slack.
    No precomputed candidate x probe x vocabulary tensor.
    """
    sources=tuple(sources);S=np.array(S,np.float64,copy=True);y=np.asarray(y,dtype=np.int64)
    coef=np.asarray(coef,np.float64);error=np.asarray(error,np.float64);n,k=S.shape
    shortlist=np.array(sorted(set(shortlist)),np.int64);prior=tuple(prior)
    req(0<n<=512 and 1<k<=65536 and len(sources)==len(set(sources))==len(contexts)==len(y)==n and coef.shape==(n,n,2) and error.shape==(n,2,k),"bounded rank-two source panel")
    req(np.isfinite(S).all() and np.isfinite(coef).all() and np.isfinite(error).all() and np.all((0<=y)&(y<k)) and set(y)<=set(shortlist) and len(shortlist)<k and np.all((0<=shortlist)&(shortlist<k)),"finite complete vocabulary and target shortlist")
    req(type(quota)is int and quota>0 and len(set(prior))==len(prior)>0 and penalty>=0 and np.isfinite(penalty),"valid fixed quota")
    I=np.arange(n);outside=np.setdiff1d(np.arange(k),shortlist,assume_unique=True)
    ylocal=np.searchsorted(shortlist,y)
    eout=error[:,:,outside];emin=eout.min(axis=2);emax=eout.max(axis=2)
    baseline=margins(S,y);base=float(utility(baseline,baseline,penalty));chosen=[];receipts=[];direct=0;screened=0
    # Error budget covers separate adds/multiplies and utility evaluation.
    max_e=np.max(np.abs(error));max_c=np.max(np.abs(coef));cap=np.max(np.abs(S))+(quota*len(prior)+1)*2*max_e*max_c
    req(np.isfinite(cap),"bounded finite forecast")
    eps=256*np.finfo(np.float64).eps*max(1.,cap)*max(1,n)*(1.+penalty)
    def delta(j):return coef[j,:,0,None]*error[j,0,None,:]+coef[j,:,1,None]*error[j,1,None,:]
    for _ in range(quota):
        for c in prior:
            pool=[i for i in range(n)if contexts[i]==c and i not in chosen]
            req(bool(pool),"eligible source dose")
            bounds={}
            if screen:
                O=S[:,outside];best_idx=outside[O.argmax(axis=1)];best=S[I,best_idx];del O
                for j in pool:
                    a,b=coef[j].T
                    v=S[:,shortlist]+a[:,None]*error[j,0,shortlist]+b[:,None]*error[j,1,shortlist]
                    target=v[I,ylocal].copy();v[I,ylocal]=-np.inf;r=v.max(axis=1)
                    upper=best+np.where(a>=0,a*emax[j,0],a*emin[j,0])+np.where(b>=0,b*emax[j,1],b*emin[j,1])
                    lower=best+a*error[j,0,best_idx]+b*error[j,1,best_idx]
                    bounds[j]=(utility(target-np.maximum(r,upper),baseline,penalty)-eps,utility(target-np.maximum(r,lower),baseline,penalty)+eps)
                best_lower=max(x[0]for x in bounds.values());active=[j for j in pool if bounds[j][1]>=best_lower];screened+=len(pool)-len(active)
            else:active=pool
            vals={}
            for j in active:
                vals[j]=utility(margins(S+delta(j),y),baseline,penalty);direct+=1
                if screen:req(bounds[j][0]<=vals[j]<=bounds[j][1],"verified candidate utility interval")
            j=min(active,key=lambda i:(-vals[i],sources[i]));chosen.append(j);S+=delta(j)
            receipts.append(dict(source=sources[j],utility=vals[j],pool=len(pool),evaluated=len(active),excluded=len(pool)-len(active),max_interval=max((hi-lo for lo,hi in bounds.values()),default=0.)))
    return dict(chosen=[sources[i]for i in chosen],receipts=receipts,before=baseline.tolist(),after=margins(S,y).tolist(),objective=utility(margins(S,y),baseline,penalty)-base,direct=direct,screened=screened,execution_permitted=False)
