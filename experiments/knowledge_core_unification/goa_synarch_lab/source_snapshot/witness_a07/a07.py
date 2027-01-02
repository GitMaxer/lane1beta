import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,json,time,sys,hashlib
from pathlib import Path
def orth(rng,d):
    q,r=np.linalg.qr(rng.normal(size=(d,d)));return q*np.sign(np.diag(r))
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-14)
def read(a,idx,score,proposed):
    sub=a[idx];by=score[idx];mid=sub@by
    l=np.sqrt(max(0,1-float(sub@sub)));r=np.sqrt(np.maximum(0,1-np.sum(by*by,axis=0)))
    rad=l*r;p=int(mid.argmax());lo=mid-rad;hi=mid+rad
    # Compute certificate for each of the two proposed endpoints independently.
    def cert(i):
        other=hi.copy();other[i]=-np.inf;return bool(lo[i]>other.max()+1e-8)
    return p,cert(p),cert(proposed)
def panel(seed,d,kind,mode,n=128,m=256):
    rng=np.random.default_rng(seed); x=orth(rng,d); r=orth(rng,d); y=x@r
    k=d//4; start=np.arange(k); avail=np.arange(k,d)
    bad=rng.choice(avail,max(2,d//8),replace=False); stale=y.copy(); shared_rot=orth(rng,d)
    if mode=='structured':stale[bad]*=-1
    elif mode=='shared':stale=x@shared_rot
    c=norm(rng.normal(size=(m,d)));target=c@r
    al=rng.normal(size=(n,d))
    if kind=='localized':
        for q in al:
            keep=rng.choice(d,max(2,d//8),replace=False);mask=np.ones(d,bool);mask[keep]=False;q[mask]*=.03
    al=norm(al)
    exact=(al@x)@c.T;truth=exact.argmax(1);proposal=(al@stale@target.T).argmax(1)
    mismatch=np.linalg.norm(y-stale,axis=1)>1e-8; score=y@target.T
    results=[]
    for budget in sorted(set([2,d//8,d//4])):
     for policy in ['static','random','query']:
      t0=time.perf_counter(); detected=passed=passwrong=cert=certwrong=prop_cert=prop_wrong=0
      for j,a in enumerate(al):
        if policy=='random':order=np.random.default_rng(seed*997+j).permutation(avail)
        elif policy=='query':order=avail[np.argsort(-abs(a[avail]),kind='stable')]
        else:order=avail
        ix=np.r_[start,order[:budget]]
        fail=bool(mismatch[ix].any());detected+=int(fail)
        passed+=int(not fail);passwrong+=int(not fail and proposal[j]!=truth[j])
        p,yes,pyes=read(a,ix,score,int(proposal[j]));cert+=int(yes);certwrong+=int(yes and p!=truth[j]);prop_cert+=int(pyes);prop_wrong+=int(pyes and proposal[j]!=truth[j])
      results.append(dict(budget=budget,policy=policy,n=n,detected=detected,passed=passed,passwrong=passwrong,cert=cert,certwrong=certwrong,proposal_cert=prop_cert,proposal_wrong=prop_wrong,rows=n*(k+budget),sec=time.perf_counter()-t0))
    return dict(seed=seed,d=d,mode=mode,kind=kind,proposal_correct=int((proposal==truth).sum()),n=n,arms=results)
def main():
    large='--large' in sys.argv
    rows=[]
    for seed in range(16,28) if large else range(6):
     for d in [16,64,128] if large else [16,64]:
      for mode in ['current','structured','shared']:
       for k in ['dense','localized']:
        p=panel(20270802+seed,d,k,mode,n=256 if large else 128,m=512 if large else 256)
        assert not any(a['certwrong'] or a['proposal_wrong'] for a in p['arms']); rows.append(p)
    Path('a07_result.json').write_text(json.dumps(dict(protocol='A07',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),panels=rows),indent=2))
    for mode in ['current','structured','shared']:
      for kind in ['dense','localized']:
        rr=[p for p in rows if p['mode']==mode and p['kind']==kind]
        print(mode,kind,'stale proposal correct',sum(p['proposal_correct'] for p in rr),'/',sum(p['n'] for p in rr))
        for pol in ['static','random','query']:
          aa=[a for r in rr for a in r['arms'] if a['policy']==pol and a['budget']==r['d']//4]
          print(pol,{f:sum(a[f] for a in aa) for f in ['n','detected','passed','passwrong','cert','certwrong','proposal_cert','proposal_wrong','rows']})
if __name__=='__main__':main()
