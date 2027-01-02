"""Partial general linear chart transfer under declared spectral bound.
Both anchor charts and cue/candidate measurements can be noisy."""
import argparse,json,time
from pathlib import Path
import numpy as np
from bounds_a08 import unit,orth,assess

def interval(X,Y,q,y,M,ex,ey,eq,ec,method):
    if not np.isfinite(M) or M<=0:raise ValueError('valid declared operator norm required')
    if min(ex,ey,eq,ec)<0 or not np.isfinite([ex,ey,eq,ec]).all():raise ValueError('valid declared error bounds required')
    if method=='orthogonal_ablation':M=1.
    if method=='target_only_ablation':ex=eq=ec=0.
    # Yobs = Xobs A + E_y - E_x A, row error ≤ ey+M ex.
    eps=ey+M*ex
    L,s,V=np.linalg.svd(X,full_matrices=False)
    if s[-1]<1e-10:raise ValueError('rank deficiency')
    T=(L/s).T
    a=q@V.T; c=a@T
    b=y@(T@Y).T
    residual=np.linalg.norm(q-a@V,axis=-1)
    center=c@Y@y.T
    rad=eps*np.sum(abs(c),axis=-1)[:,None]
    if method=='free_residual':
        r=np.full(len(y),M)
    else:
        be=min(eps*np.sqrt(X.shape[0])/s[-1],eps*np.linalg.norm(np.sum(abs(T),axis=1)))
        lb=np.maximum(0,np.linalg.norm(b,axis=-1)-be)
        # true projection ||V A y|| <= M for unit y. If invalid model says otherwise,
        # clip is intentionally wrong for ablation; strict caller can reject impossible rows.
        if method=='general' and np.any(lb>M+1e-9):raise ValueError('incompatible declared norm/noise')
        r=np.sqrt(np.maximum(0,M*M-np.minimum(M,lb)**2))
    rad=rad+residual[:,None]*r[None,:]+M*(eq+ec)
    return center-rad,center+rad

def perturb(rng,x,e,normalize=False):
    if e==0:return x.copy()
    # use half epsilon before normalization: <= eps by triangle and norm diff.
    amount=e/2 if normalize else e
    z=x+unit(rng.normal(size=x.shape))*rng.uniform(.5*amount,amount,size=(len(x),1))
    return unit(z) if normalize else z

def panel(seed,d,M,noise,local,nq,ncand,targets):
    rng=np.random.default_rng(seed)
    P=orth(rng,d);U=orth(rng,d);V=orth(rng,d)
    A=(U*np.geomspace(M,M/4,d))@V.T if M!=1 else U@V.T
    k=d//2
    ex,ey,eq,ec=noise
    Xt=P[:k]
    Yt=Xt@A
    X=perturb(rng,Xt,ex); Y=perturb(rng,Yt,ey)
    z=rng.normal(size=(nq,d))
    if local:z[:,k:]*=.025
    qt=unit(z@P)
    yt=unit(rng.normal(size=(ncand,d)))
    if targets=='near':yt[:nq]=unit(unit(qt@A)+.06*rng.normal(size=(nq,d)))
    q=perturb(rng,qt,eq,True); y=perturb(rng,yt,ec,True)
    truth=qt@A@yt.T
    modes=['general','free_residual','orthogonal_ablation','target_only_ablation']
    result={}
    for m in modes:
        t=time.perf_counter();lo,hi=interval(X,Y,q,y,M,ex,ey,eq,ec,m)
        result[m]=assess(lo,hi,truth);result[m]['ms']=(time.perf_counter()-t)*1e3
    return dict(seed=seed,d=d,M=M,actual_norm=float(np.linalg.norm(A,2)),noise=noise,local=local,targets=targets,result=result)

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[1409,1423,1427,1429]);p.add_argument('--dims',type=int,nargs='+',default=[16,64]);p.add_argument('--nq',type=int,default=128);p.add_argument('--ncand',type=int,default=256);p.add_argument('--output',default='result.json');a=p.parse_args()
 noises=[(0,0,0,0),(.005,.005,0,0),(.005,.005,.005,.005),(.03,.005,.02,.02)]
 res=[panel(s,d,m,n,l,a.nq,a.ncand,t) for s in a.seeds for d in a.dims for m in [1,2,4] for n in noises for l in [True,False] for t in ['random','near']]
 Path(a.output).write_text(json.dumps(res,indent=2))
 for m in [1,2,4]:
  for n in noises:
   for l in [True,False]:
    v=[b['result'] for b in res if b['M']==m and tuple(b['noise'])==n and b['local']==l]
    print(m,n,l,{k:tuple(sum(x[k][i] for x in v) for i in ['n','cert','wrong','bound_viol']) for k in v[0]})
 print('panels',len(res),'query count per policy',sum(b['result']['general']['n'] for b in res))
if __name__=='__main__':main()
