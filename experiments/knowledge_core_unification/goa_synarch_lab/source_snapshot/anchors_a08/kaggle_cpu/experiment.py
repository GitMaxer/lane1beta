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

def panel(seed,d,cond,eps,nq,ncand,local):
    rng=np.random.default_rng(seed)
    k=d//2
    P=orth(rng,d)
    R=orth(rng,d)
    # exact known X row space; condition controlled independent of norm/angles.
    M=orth(rng,k)@np.diag(np.geomspace(1,1/cond,k))@orth(rng,k)
    X=M@P[:k]
    Ytrue=X@R
    # row-normalized source anchor X and target pair; noise radius eps on normalized pairs
    norms=np.linalg.norm(X,axis=1,keepdims=True)
    X=X/norms; Ytrue=Ytrue/norms
    noise=unit(rng.normal(size=Ytrue.shape))*eps*rng.uniform(.5,1,size=(k,1))
    Y=Ytrue+noise
    q0=rng.normal(size=(nq,d))
    if local:q0[:,k:]*=.025
    q=unit(q0@P)
    truth_q=q@R
    # matched near-correct among random distractors; all candidates unit.
    cand=unit(rng.normal(size=(ncand,d)))
    cand[:nq]=unit(truth_q+.05*rng.normal(size=(nq,d)))
    truth=truth_q@cand.T
    result={}
    for m in ['naive','spectral','rowwise','hybrid']:
        t=time.perf_counter()
        lo,hi=intervals(X,Y,q,cand,eps,m)
        result[m]=assess(lo,hi,truth)
        result[m]['ms']=(time.perf_counter()-t)*1e3
    return dict(seed=seed,d=d,k=k,condition=cond,actual_condition=float(np.linalg.cond(X)),eps=eps,local=local,results=result)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[201,203,207,211])
    p.add_argument('--dims',type=int,nargs='+',default=[16,64])
    p.add_argument('--nq',type=int,default=128)
    p.add_argument('--ncand',type=int,default=256)
    p.add_argument('--output',default='result.json')
    a=p.parse_args()
    res=[panel(s,d,c,e,a.nq,a.ncand,l) for s in a.seeds for d in a.dims for c in [1,4,16,128] for e in [0,.005,.03] for l in [True,False]]
    Path(a.output).write_text(json.dumps(res,indent=2))
    for local in [True,False]:
      for cond in [1,4,16,128]:
       for eps in [0,.005,.03]:
        v=[x['results'] for x in res if x['local']==local and x['condition']==cond and x['eps']==eps]
        print(local,cond,eps, {m:tuple(sum(x[m][key] for x in v) for key in ['n','cert','wrong','bound_viol']) for m in v[0]})
    print('panels',len(res),'query count per method',sum(x['results']['hybrid']['n'] for x in res))
if __name__=='__main__':
    import sys, hashlib
    print("SOURCE_SHA256", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    sys.argv=[sys.argv[0],"--seeds",*map(str,range(1808,1820)),"--dims","16","64","128","--nq","256","--ncand","512","--output","/kaggle/working/result.json"]
    main()
