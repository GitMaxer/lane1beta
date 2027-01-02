"""A05: when to apply pairwise contrast before requesting more anchors.
Declaration: eps bounded row noise, orthogonal pair charts, local candidate set.
Compare scalar-only vs always-contrast vs adaptive (<=16 ambiguous candidates or
90% query energy already resolved). Same query-directed anchor order; stop
at first sound certificate. No learned threshold, no truth access. Count
geometry query cost and actual extra anchor reads, contrast pair checks.
"""
from a04 import orth,norm
import numpy as np,json,time,sys,hashlib
from pathlib import Path
def read(a,idx,obs_scores,tc,eps,mode):
    q=a[idx]; yy=obs_scores[idx]
    mid=q@yy
    left=np.sqrt(max(0.,1-float(q@q))) if len(idx)<len(a) else 0.
    ee=eps*np.sum(abs(q)); ek=eps*np.sqrt(len(idx))
    right=np.sqrt(np.maximum(0.,1-np.clip(np.linalg.norm(yy,axis=0)-ek,0,1)**2))
    rad=ee+left*right
    p=int(mid.argmax()); unresolved=np.flatnonzero(mid+rad >= mid[p]-rad[p]-1e-9); unresolved=unresolved[unresolved!=p]
    if not len(unresolved):return p,True,0
    if mode=='scalar' or (mode=='gated' and len(unresolved)>16 and left**2>.1):return p,False,0
    ob=yy[:,p,None]-yy[:,unresolved]; dn=np.linalg.norm(tc[p]-tc[unresolved],axis=1)
    proj=np.maximum(np.linalg.norm(ob,axis=0)-ek*dn,0)
    rem=np.sqrt(np.maximum(dn*dn-proj*proj,0))
    lower=mid[p]-mid[unresolved]-ee*dn-left*rem
    return p,bool(np.all(lower>1e-9)),len(unresolved)
def panel(seed,d,eps,kind,n=96,m=256):
    rng=np.random.default_rng(seed)
    x=orth(rng,d); r=orth(rng,d); y=x@r
    obs=y+norm(rng.normal(size=y.shape))*rng.uniform(0,eps,size=(d,1))
    candidates=norm(rng.normal(size=(m,d))); tc=candidates@r; obs_scores=obs@tc.T
    al=rng.normal(size=(n,d))
    if kind=='localized':
        for q in al:
            keep=rng.choice(d,max(2,d//8),replace=False); mask=np.ones(d,bool);mask[keep]=False;q[mask]*=.03
    al=norm(al); truth=((al@x)@candidates.T).argmax(1)
    k=d//4; extra=d//4; start=np.arange(k); avail=np.arange(k,d)
    out={}; signatures={}
    for mode in ('scalar','full','gated'):
        found=wrong=anchors=tests=pairs=0;t=time.perf_counter(); sig=[]
        for j,q in enumerate(al):
            order=avail[np.argsort(-abs(q[avail]),kind='stable')];used=start.copy()
            for step in range(extra+1):
                pred,ok,p=read(q,used,obs_scores,tc,eps,mode);tests+=1;pairs+=p
                if ok:
                    found+=1;wrong+=int(pred!=truth[j]);break
                if step<extra: used=np.r_[used,order[step]]
            anchors+=step; sig.append((bool(ok),int(pred) if ok else -1,step))
        signatures[mode]=sig
        out[mode]=dict(n=n,certified=found,wrong=wrong,anchors=anchors,tests=tests,pairs=pairs,seconds=time.perf_counter()-t)
    return dict(seed=seed,d=d,eps=eps,kind=kind,methods=out,gated_full_mismatch=sum(a!=b for a,b in zip(signatures["gated"],signatures["full"])))
if __name__=='__main__':
    rows=[]
    for seed in range(4):
     for d in [16,64]:
      for e in [0.,.005,.03]:
       for k in ['dense','localized']:
        p=panel(20270502+seed,d,e,k)
        assert not any(m['wrong'] for m in p['methods'].values());rows.append(p)
    Path('a05_result.json').write_text(json.dumps(dict(protocol='A05',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),panels=rows),indent=2))
    for k in ['dense','localized']:
      for e in [0.,.005,.03]:
        rr=[p for p in rows if p['kind']==k and p['eps']==e]
        print(k,e,{m:{f:sum(p['methods'][m][f] for p in rr) for f in ['n','certified','wrong','anchors','tests','pairs','seconds']} for m in ['scalar','full','gated']})
