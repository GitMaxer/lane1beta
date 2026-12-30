"""Exact Frobenius Gram of actual two-position local rank-one updates."""
import numpy as np
def req(v,m):
    if not v:raise ValueError(m)
def gram(Z,E,g):
    Z=np.asarray(Z,np.float64);E=np.asarray(E,np.float64);g=np.asarray(g,np.float64)
    n,p,d=Z.shape
    req(0<n<=512 and p==2 and E.ndim==3 and E.shape[:2]==(n,p) and g.shape==(n,p) and np.isfinite(Z).all() and np.isfinite(E).all() and np.isfinite(g).all(),"bounded finite true source factors")
    # (z e^T, v w^T)_F = (z·v)(e·w), including cross-positions.
    K=(Z*g[:,:,None]).reshape(2*n,d);V=E.reshape(2*n,E.shape[2]);G=(K@K.T)*(V@V.T)
    G=G.reshape(n,2,n,2).sum(axis=(1,3));req(np.max(np.abs(G-G.T))<1e-10,"symmetric factor Gram")
    return G
def choose(G,sources,contexts,prior,quota,target="old"):
    G=np.asarray(G,np.float64);n=len(sources);dose=len(prior)*quota
    req(G.shape==(n,n) and len(set(sources))==n==len(contexts) and np.isfinite(G).all() and target in ("old","all"),"valid source inventory")
    mask=np.array([c in prior or target=="all"for c in contexts]);w=mask.astype(np.float64)*dose/mask.sum()
    def loss(r):return float(r@G@r)
    r=w.copy();ids=[];trace=[]
    for _ in range(quota):
        for c in prior:
            pool=[i for i in range(n)if contexts[i]==c and i not in ids];req(bool(pool),"exact fixed dose")
            # residual minus a candidate row, identical comparison without
            # materializing per-source parameter matrices.
            v=G@r
            j=min(pool,key=lambda i:(G[i,i]-2*v[i],sources[i]));r[j]-=1.;ids.append(j);trace.append(loss(r))
    return dict(chosen=[sources[i]for i in ids],residual_sq=loss(r),target_sq=loss(w),trace=trace,execution_permitted=False)
