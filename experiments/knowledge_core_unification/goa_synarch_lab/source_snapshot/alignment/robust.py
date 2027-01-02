"""A02: deterministic bounded-noise chart transport intervals.
No observed truth used for eligibility, only the declared per-anchor error budget.
For orthonormal X and physical Y*=XR, row-wise ||E_i||<=eps:
q·R·y = (qX^T)(Yobs y) + error + q_perp·R·y_perp.
|error| <= eps ||q X^T||_1 for unit y.
||Y* y|| >= max(||Yobs y||-eps sqrt(k), 0).
"""
from alignment import orth,normalize
import numpy as np,time,json
from pathlib import Path
import hashlib

def panel(seed,d,k,frac,eps,n=128,m=256):
    rng=np.random.default_rng(seed)
    q=orth(rng,d); r=orth(rng,d); x=q[:k]; y=x@r
    noise=normalize(rng.normal(size=y.shape))*rng.uniform(0,eps,size=(k,1))
    obs=y+noise
    c=normalize(rng.normal(size=(m,d))); target=c@r
    qq=rng.normal(size=(n,d)); p=(qq@x.T)@x; z=qq-p
    queries=normalize(normalize(p)*np.sqrt(frac)+normalize(z)*np.sqrt(1-frac)) if k<d else normalize(qq)
    actual=queries@c.T; truth=actual.argmax(1)
    a=queries@x.T; by=obs@target.T
    t=time.perf_counter()
    mid=a@by
    l=np.sqrt(np.maximum(0,1-np.sum(a*a,axis=1)))
    b_lower=np.clip(np.linalg.norm(by,axis=0)-eps*np.sqrt(k),0,1)
    rr=np.sqrt(np.maximum(0,1-b_lower*b_lower))
    rad=eps*np.sum(np.abs(a),axis=1)[:,None]+l[:,None]*rr[None,:]
    lo=mid-rad; hi=mid+rad
    # More exact pairwise contrast: the same shared error E and complement act on y_i-y_j.
    # A winner whose pairwise lower margins all positive is certified.
    i=np.arange(n); pred=mid.argmax(1)
    other=hi.copy(); other[i,pred]=-np.inf
    accept=lo[i,pred]>other.max(1)+1e-9
    pair_accept=np.empty(n,dtype=bool); violations=0
    for j in range(n):
        dif=target[pred[j]]-target
        ob=by[:,pred[j],None]-by
        dn=np.linalg.norm(dif,axis=1)
        proj_lower=np.maximum(np.linalg.norm(ob,axis=0)-eps*np.sqrt(k)*dn,0)
        rem=np.sqrt(np.maximum(dn*dn-proj_lower**2,0))
        pair_rad=eps*np.sum(np.abs(a[j]))*dn+l[j]*rem
        lower=(mid[j,pred[j]]-mid[j])-pair_rad
        margin=actual[j,pred[j]]-actual[j]
        violations+=int((margin<lower-1e-9).sum())
        lower[pred[j]]=np.inf
        pair_accept[j]=np.min(lower)>1e-9
    return dict(d=d,k=k,seed=seed,frac=frac,eps=eps,n=n,point_correct=int((pred==truth).sum()),
      separate_admitted=int(accept.sum()),separate_wrong=int((accept&(pred!=truth)).sum()),pair_admitted=int(pair_accept.sum()),pair_wrong=int((pair_accept&(pred!=truth)).sum()),pair_violations=violations,
      interval_violations=int(((actual<lo-1e-9)|(actual>hi+1e-9)).sum()),ms=(time.perf_counter()-t)*1000)
if __name__=="__main__":
    rows=[]
    for seed in range(4):
        for d in [16,64]:
            for k in [d//4,d//2,3*d//4,d]:
                for f in [.25,.75,1.]:
                    for e in [0.,.005,.03]:
                        rows.append(panel(20270202+seed,d,k,f,e))
    assert not any(r['separate_wrong'] or r['pair_wrong'] or r['interval_violations'] or r['pair_violations'] for r in rows)
    out={"protocol":"A02","source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"panels":rows}
    Path("a02_result.json").write_text(json.dumps(out,indent=2))
    for e in [0.,.005,.03]:
        sel=[r for r in rows if r['eps']==e]
        print(e,{k:sum(r[k] for r in sel) for k in ['n','point_correct','separate_admitted','separate_wrong','pair_admitted','pair_wrong','interval_violations','pair_violations']})
