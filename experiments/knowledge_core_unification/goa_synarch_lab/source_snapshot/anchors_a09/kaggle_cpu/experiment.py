"""Partial orthogonal chart transport with exact, nonorthogonal source anchors.
No native data; target rows have declared L2 error <= eps. Float64 fixture."""
import json, argparse, time
import numpy as np
from pathlib import Path

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-300)

def orth(rng,d):
    return np.linalg.qr(rng.normal(size=(d,d)))[0]

def intervals(X,Y,q,cands,eps,method):
    # unit q, unit candidate rows
    if method == 'naive':
        # Invalid ablation: normalized rows treated as orthonormal.
        X=unit(X); Y=unit(Y)
        a=q@X.T
        b=cands@Y.T
        residual=np.sqrt(np.maximum(0,1-np.sum(a*a,axis=-1)))
        center=a@b.T
        rad=eps*np.sum(abs(a),axis=-1)[:,None]+residual[:,None]*np.sqrt(np.maximum(0,1-np.sum(b*b,axis=-1)))[None,:]
    else:
        L,s,V=np.linalg.svd(X,full_matrices=False)
        if s[-1] < 1e-10: raise ValueError('rank deficiency: reduce basis and recompute')
        T=(L/s).T
        a=q@V.T
        c=a@T
        b=cands@(T@Y).T
        residual=np.linalg.norm(q-a@V,axis=-1)
        center=c@Y@cands.T
        # exact row error bound on dot product. a^T T e = c^T e.
        rad=eps*np.sum(abs(c),axis=-1)[:,None]
        if method=='spectral':
            b_err=eps*np.sqrt(X.shape[0])/s[-1]
        elif method=='rowwise':
            # For |e_i|<=eps, |(T e)_j|<=eps*sum_i |T_ji|.
            b_err=eps*np.linalg.norm(np.sum(abs(T),axis=1))
        elif method=='hybrid':
            b_err=min(eps*np.sqrt(X.shape[0])/s[-1],eps*np.linalg.norm(np.sum(abs(T),axis=1)))
        else: raise ValueError(method)
        lo=np.maximum(0,np.linalg.norm(b,axis=-1)-b_err)
        rad=rad+residual[:,None]*np.sqrt(np.maximum(0,1-np.minimum(lo,1)**2))[None,:]
    return center-rad,center+rad

def assess(lo,hi,truth):
    winner=lo.argmax(axis=1)
    other=hi.copy()
    other[np.arange(len(winner)),winner]=-np.inf
    ok=lo[np.arange(len(winner)),winner]>other.max(axis=1)+1e-10
    good=winner==truth.argmax(axis=1)
    violation=(truth<lo-1e-9)|(truth>hi+1e-9)
    return dict(n=len(winner),cert=int(ok.sum()),wrong=int((ok&~good).sum()),bound_viol=int(violation.sum()),mean_width=float((hi-lo).mean()))


"""Source-only next-anchor selection minimizing a conservative worst-case read radius.
Exact equal additional witness counts; no source observations before choosing each row."""
import argparse,json,time
from pathlib import Path
import numpy as np


def select(X,pool,q,n,eps,policy,rng):
    chosen=[]; avail=np.ones(len(pool),bool)
    for _ in range(n):
        S=X if not chosen else np.concatenate((X,pool[chosen]),axis=0)
        u,s,v=np.linalg.svd(S,full_matrices=False)
        T=(u/s).T
        a=q@v.T
        c=a@T
        qres=q-a@v
        b=pool@v.T
        p=b@T
        e=pool-b@v
        norm2=np.sum(e*e,axis=1)
        valid=avail&(norm2>1e-12)
        dots=e@qres
        alpha=np.divide(dots,norm2,out=np.zeros_like(dots),where=valid)
        projected=np.sqrt(np.maximum(0,np.dot(qres,qres)-alpha*dots))
        l1=np.sum(abs(c[None,:]-alpha[:,None]*p),axis=1)+abs(alpha)
        if policy=='correlation': score=-abs(pool@q)
        elif policy=='residual': score=projected
        elif policy=='novelty': score=-norm2
        elif policy=='robust': score=projected+eps*l1
        elif policy=='random': score=rng.random(len(pool))
        else: raise ValueError(policy)
        score[~valid]=np.inf
        idx=int(np.argmin(score))
        if not np.isfinite(score[idx]): raise ValueError('not enough independent anchors')
        chosen.append(idx); avail[idx]=False
    return chosen

def panel(seed,d,eps,kind,nq,nbudget):
    rng=np.random.default_rng(seed)
    P=orth(rng,d); R=orth(rng,d)
    k=d//4; n=4*d
    X=P[:k]
    # same full source row bank for all policies; true orientation unknown until each row request
    g=rng.normal(size=(n,d))
    if kind=='clustered':
        g[:n//2,k:]*=.015
        g[n//2:,k:]*=.5
    elif kind=='mixed':
        g[:n//2,k:]*=.1
    elif kind!='spread':raise ValueError(kind)
    pool=unit(g@P)
    allX=np.concatenate((X,pool),axis=0)
    Y=allX@R+unit(rng.normal(size=allX.shape))*rng.uniform(.5*eps,eps,size=(len(allX),1))
    w=rng.normal(size=(nq,d))
    # q concentrated in known axes + one direction in unknown subspace
    w[:,k:]*=.08
    j=rng.integers(k,d,size=nq)
    w[np.arange(nq),j]+=rng.choice([-1,1],size=nq)*np.sqrt(k)*.65
    q=unit(w@P)
    cands=unit(rng.normal(size=(max(nq,128),d)))
    cands[:nq]=unit(q@R+.06*rng.normal(size=(nq,d)))
    truth=q@R@cands.T
    result={}
    for policy in ['random','correlation','novelty','residual','robust']:
        total=dict(n=0,cert=0,wrong=0,bound_viol=0,coef_l1=0.,residual=0.,condition=0.,reads=0)
        t=time.perf_counter()
        for i in range(nq):
            chosen=select(X,pool,q[i],nbudget,eps,policy,np.random.default_rng(seed+i))
            ids=np.r_[np.arange(k),np.array(chosen)+k]
            Z=allX[ids]
            L,s,V=np.linalg.svd(Z,full_matrices=False)
            a=q[i]@V.T
            total['coef_l1']+=float(np.sum(abs(a@(L/s).T)))
            total['residual']+=float(np.linalg.norm(q[i]-a@V))
            total['condition']+=float(s[0]/s[-1])
            total['reads']+=len(chosen)
            lo,hi=intervals(Z,Y[ids],q[i:i+1],cands,eps,'hybrid')
            r=assess(lo,hi,truth[i:i+1])
            for key in ['n','cert','wrong','bound_viol']:total[key]+=r[key]
        total['ms']=(time.perf_counter()-t)*1e3
        result[policy]=total
    return dict(seed=seed,d=d,eps=eps,kind=kind,budget=nbudget,results=result)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[3001,3007,3011,3019])
    p.add_argument('--dims',type=int,nargs='+',default=[16,64])
    p.add_argument('--nq',type=int,default=32)
    p.add_argument('--output',default='result.json')
    a=p.parse_args()
    res=[panel(s,d,e,k,a.nq,b) for s in a.seeds for d in a.dims for e in [0,.005,.03] for k in ['clustered','mixed','spread'] for b in [2,4]]
    Path(a.output).write_text(json.dumps(res,indent=2))
    for k in ['clustered','mixed','spread']:
      for b in [2,4]:
       for e in [0,.005,.03]:
        v=[x['results'] for x in res if x['kind']==k and x['budget']==b and x['eps']==e]
        print(k,b,e,{m:tuple(round(sum(x[m][key] for x in v),3) for key in ['n','cert','wrong','bound_viol','coef_l1','residual','ms']) for m in v[0]})
    print('panels',len(res),'query count per method',sum(x['results']['robust']['n'] for x in res))
if __name__=='__main__':
    import sys, hashlib
    print("SOURCE_SHA256", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    sys.argv=[sys.argv[0],"--seeds",*map(str,range(1909,1917)),"--dims","16","64","--nq","64","--output","/kaggle/working/result.json"]
    main()
