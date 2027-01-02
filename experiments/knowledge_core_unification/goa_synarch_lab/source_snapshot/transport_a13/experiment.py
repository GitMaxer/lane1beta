"""One current witness set for the whole effective operator subspace.
Requires real source/target correspondence for each selected row; no arbitrary
direction becomes an observed HKB anchor by constructing it."""
import argparse,json,time
from pathlib import Path
import numpy as np
from bounds_a08 import intervals,unit,orth,assess

def choose(pool,target,k,policy,rng):
    # target rows are fixed FIT operator subspace (or first query)
    ids=[]; Q=np.empty((0,pool.shape[1]))
    for _ in range(k):
        res=pool-(pool@Q.T)@Q
        n=np.linalg.norm(res,axis=1)
        valid=n>1e-10
        valid[ids]=False
        R=np.divide(res,n[:,None],out=np.zeros_like(res),where=n[:,None]>1e-10)
        if policy=='random':score=rng.random(len(pool))
        else:score=np.sum((R@target.T)**2,axis=1)
        score[~valid]=-np.inf
        idx=int(np.argmax(score))
        if not np.isfinite(score[idx]):raise ValueError('not enough source rank')
        ids.append(idx)
        Q=np.r_[Q,R[idx:idx+1]]
    return ids

def panel(seed,d,r,eps,available,tail,nq,ncand,targets):
    rng=np.random.default_rng(seed)
    P=orth(rng,d)
    B=P[:r+1]
    R=orth(rng,d)
    k=r+1
    pool=unit(rng.normal(size=(4*d,d)))
    # Actual current witnesses, special structured fixture (if present).
    # If omitted, cannot just synthesize them: only random current bank rows.
    if available:pool=np.r_[B,pool]
    Y=pool@R+unit(rng.normal(size=pool.shape))*rng.uniform(.5*eps,eps,size=(len(pool),1))
    coef=rng.normal(size=(nq,d));coef[:,k:]*=tail
    q=unit(coef@P)
    cands=unit(rng.normal(size=(ncand,d)))
    if targets=='near':cands[:nq]=unit(q@R+.06*rng.normal(size=(nq,d)))
    truth=q@R@cands.T
    result={}
    for policy in ['random_shared','first_query','operator_shared','full_current']:
        t=time.perf_counter()
        if policy=='full_current':
            X=P
            obs=X@R+unit(rng.normal(size=X.shape))*eps # same upper bound, not same rows
        else:
            ids=choose(pool,B if policy=='operator_shared' else q[:1],k,'random' if policy=='random_shared' else 'greedy',np.random.default_rng(seed+1))
            X=pool[ids];obs=Y[ids]
        lo,hi=intervals(X,obs,q,cands,eps,'hybrid')
        m=assess(lo,hi,truth)
        m.update(reads=len(X),ms=(time.perf_counter()-t)*1e3,subspace_resid=float(np.linalg.norm(B-B@np.linalg.pinv(X)@X)),query_resid=float(np.mean(np.linalg.norm(q-q@np.linalg.pinv(X)@X,axis=1))))
        result[policy]=m
    # source q-dependent witness selection; stronger but much more acquisition
    t=time.perf_counter();m=dict(n=0,cert=0,wrong=0,bound_viol=0,reads=0)
    for i in range(nq):
        ids=choose(pool,q[i:i+1],k,'greedy',np.random.default_rng(seed+i))
        lo,hi=intervals(pool[ids],Y[ids],q[i:i+1],cands,eps,'hybrid')
        a=assess(lo,hi,truth[i:i+1])
        for key in ['n','cert','wrong','bound_viol']:m[key]+=a[key]
        m['reads']+=k
    m['ms']=(time.perf_counter()-t)*1e3
    result['per_query']=m
    return dict(seed=seed,d=d,r=r,eps=eps,available=available,tail=tail,targets=targets,result=result)

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[1301,1303,1307,1319]);p.add_argument('--dims',type=int,nargs='+',default=[32,64]);p.add_argument('--nq',type=int,default=128);p.add_argument('--ncand',type=int,default=256);p.add_argument('--output',default='result.json');a=p.parse_args()
 res=[panel(s,d,r,e,v,t,a.nq,a.ncand,m) for s in a.seeds for d in a.dims for r in [2,8] for e in [0,.005,.03] for v in [True,False] for t in [0,.05] for m in ['random','near']]
 Path(a.output).write_text(json.dumps(res,indent=2))
 for m in ['random','near']:
  for v in [True,False]:
   for t in [0,.05]:
    for e in [0,.005,.03]:
     vv=[b['result'] for b in res if b['targets']==m and b['available']==v and b['tail']==t and b['eps']==e]
     print(m,v,t,e,{n:tuple(round(sum(x[n][key] for x in vv),4) for key in ['n','cert','wrong','bound_viol','reads','ms']) for n in vv[0]})
 print('panels',len(res),'query count per policy',sum(b['result']['operator_shared']['n'] for b in res))
if __name__=='__main__':main()
