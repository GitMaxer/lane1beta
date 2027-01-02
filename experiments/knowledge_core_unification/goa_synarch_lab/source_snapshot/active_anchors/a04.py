import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np,json,time,sys,hashlib
from pathlib import Path
def orth(rng,d):
    q,r=np.linalg.qr(rng.normal(size=(d,d))); return q*np.sign(np.diag(r))
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-14)
def read(alpha,idx,target_obs,eps):
    a=alpha[idx]; yy=target_obs[idx]
    mid=a@yy
    left=np.sqrt(max(0.,1-float(a@a))) if len(idx)<len(alpha) else 0.
    right=np.sqrt(np.maximum(0.,1-np.clip(np.linalg.norm(yy,axis=0)-eps*np.sqrt(len(idx)),0,1)**2))
    rad=eps*np.sum(abs(a))+left*right
    p=int(mid.argmax()); lo=mid[p]-rad[p]; hi=mid+rad; hi[p]=-np.inf
    return p,bool(lo>hi.max()+1e-9)
def panel(seed,d,eps,kind,n=96,m=256):
    rng=np.random.default_rng(seed)
    x=orth(rng,d); r=orth(rng,d)
    y=x@r; obs=y+norm(rng.normal(size=y.shape))*rng.uniform(0,eps,size=(d,1))
    candidates=norm(rng.normal(size=(m,d))); tc=candidates@r
    obs_scores=obs@tc.T
    source_coefs=rng.normal(size=(n,d))
    if kind=='localized':
        for a in source_coefs:
            ix=rng.choice(d,max(2,d//8),replace=False); mask=np.ones(d,bool); mask[ix]=False;a[mask]*=.03
    source_coefs=norm(source_coefs)
    exact=(source_coefs@x)@candidates.T; truth=exact.argmax(1)
    k=d//4; extra=d//4
    start=np.arange(k); avail=np.arange(k,d)
    out={}
    for mode in ('static','random','query'):
        t=time.perf_counter(); certified=wrong=forced=spent=tests=capcert=capwrong=0
        for j,a in enumerate(source_coefs):
            if mode=='static': order=avail
            elif mode=='random': order=np.random.default_rng(seed*1009+j).permutation(avail)
            else: order=avail[np.argsort(-abs(a[avail]),kind='stable')]
            used=start.copy(); found=False
            for z in range(extra+1):
                pred,ok=read(a,used,obs_scores,eps); tests+=1
                if ok:
                    certified+=1;wrong+=int(pred!=truth[j]);spent+=z;found=True;break
                if z<extra: used=np.append(used,order[z])
            if not found:spent+=extra
            dp,dc=read(a,np.r_[start,order[:extra]],obs_scores,eps)
            capcert+=int(dc);capwrong+=int(dc and dp!=truth[j]);forced+=int(dp==truth[j])
        out[mode]=dict(n=n,certified=certified,wrong=wrong,anchor_additions=spent,tests=tests,cap_certified=capcert,cap_wrong=capwrong,cap_forced_correct=forced,seconds=time.perf_counter()-t)
    return dict(seed=seed,d=d,eps=eps,kind=kind,k=k,extra=extra,candidates=m,methods=out)
def main():
    large='--large' in sys.argv
    seeds=range(16,28) if large else range(4)
    dims=[16,64,128] if large else [16,64]
    panels=[]
    for seed in seeds:
      for d in dims:
       for eps in [0.,.005,.03]:
        for kind in ['dense','localized']:
            p=panel(20270402+seed,d,eps,kind,n=192 if large else 96,m=512 if large else 256)
            assert all(v['wrong']==v['cap_wrong']==0 for v in p['methods'].values());panels.append(p)
    r=dict(protocol='A04',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),panels=panels)
    Path('a04_result.json').write_text(json.dumps(r,indent=2))
    for kind in ['dense','localized']:
      for eps in [0.,.005,.03]:
        rows=[p for p in panels if p['kind']==kind and p['eps']==eps]
        print(kind,eps,{m:{k:sum(p['methods'][m][k] for p in rows) for k in ['n','certified','wrong','anchor_additions','cap_certified','cap_forced_correct']} for m in ['static','random','query']})
if __name__=='__main__':main()
