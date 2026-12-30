"""Research-only full-vocabulary selection with conservative fast exit."""
import numpy as np
from certificate import stream_bounds,update_bound,certified
def utility(m,base,penalty=4.):
    return float(-np.logaddexp(0.,-m).sum()-penalty*np.maximum(np.minimum(base,.05)-m,0.)[base>0].sum())
def margin(S,y):
    v=S.copy();val=v[np.arange(len(y)),y].copy();v[np.arange(len(y)),y]=-np.inf;return val-v.max(axis=1)
def choose(W,X,y,C,G,E,probe,candidate,ctx,prior,quota,known,exact_fallback):
    """Return no execution authority. Caller owns actual current W/source.
    Fallback is entire original full-vocab calculation, never a partial
    mixed heuristic. Near ties or unresolved rivals refuse fast path."""
    W=np.asarray(W);X=np.asarray(X,np.float64);C=np.asarray(C,np.float64);G=np.asarray(G,np.float64);E=np.asarray(E,np.float64)
    n=len(probe);m=len(candidate);v=W.shape[1];known=np.array(sorted(set(known)),int);y=np.asarray(y,dtype=int)
    require= lambda b,msg: None if b else (_ for _ in ()).throw(ValueError(msg))
    require(W.dtype==np.float32 and W.ndim==2 and W.shape[0]==X.shape[1] and X.shape[0]==n and C.shape==(m,2,n)and G.shape==(m,2)and E.shape==(m,2,v)and len(set(probe))==n==len(ctx) and len(set(candidate))==m and set(candidate)<=set(probe)and set(y)<=set(known),"bounded current source panel")
    require(all(np.isfinite(x).all()for x in (W,X,C,G,E)) and np.max(np.abs(X))<=1e6 and np.max(np.abs(W))<=1e6 and np.max(np.abs(C))<=1e6 and np.max(np.abs(E))<=1.00001 and np.all((0<=G)&(G<=1e6)),"bounded finite forecast")
    c=[ctx[probe.index(s)]for s in candidate];require(all(x in prior for x in c)and len(prior)*quota==12 and all(c.count(x)>=quota for x in prior),"fixed balanced actual candidate dose")
    def fallback(reason,rows):
        r=exact_fallback();return dict(mode="fallback_exact_full",reason=reason,certified_rows=rows,result=r,execution_permitted=False)
    U,O,peak=stream_bounds(W,X,known);B=X@W[:,known].astype(np.float64);yl=np.searchsorted(known,y);base=margin(B,yl)
    if not certified(B,yl,U).all():return fallback("unresolved_current_omitted_rival",0)
    chosen=[];receipts=[];rows=0;min_gap=np.inf
    known_E=E[:,:,known];off_E=E[:,:,O]
    for _ in range(quota):
        for context in prior:
            pool=[i for i in range(m)if c[i]==context and i not in chosen];vals=[]
            for j in pool:
                a=C[j].T*G[j]
                u=np.nextafter(U+update_bound(a,off_E[j]),np.inf)
                d=G[j,0]*(C[j,0,:,None]*known_E[j,0,None,:])+G[j,1]*(C[j,1,:,None]*known_E[j,1,None,:])
                v0=B+d;ok=certified(v0,yl,u)
                rows+=int(ok.sum())
                if not ok.all():return fallback("unresolved_candidate_omitted_rival",rows)
                vals.append((utility(margin(v0,yl),base),candidate[j],j,u,v0))
            vals.sort(key=lambda t:(-t[0],t[1]));best=vals[0]
            if len(vals)>1:
                gap=best[0]-vals[1][0];min_gap=min(min_gap,gap)
                # Deliberately conservative FP64 numerical ambiguity buffer.
                slack=1e-9*max(1.,abs(best[0]),abs(vals[1][0]))*n
                if gap<=slack:return fallback("near_tied_numerical_utility",rows)
            _,_,j,U,B=best;chosen.append(j);receipts.append(dict(source=candidate[j],utility=best[0]))
    out=dict(chosen=[candidate[j]for j in chosen],before=base.tolist(),after=margin(B,yl).tolist(),objective=utility(margin(B,yl),base)-utility(base,base),receipts=receipts)
    return dict(mode="certified_shortlist",certified_rows=rows,min_winning_utility_gap=float(min_gap)if np.isfinite(min_gap)else None,stream_peak_chunk_bytes=peak,result=out,execution_permitted=False)
