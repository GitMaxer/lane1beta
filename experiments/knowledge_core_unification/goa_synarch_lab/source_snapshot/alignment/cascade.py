"""A03 source-aware cascade: exact cheap scalar interval -> pairwise for unresolved candidates.
Compute count of actual pairwise candidates, not an asserted whole-organism acceleration.
"""
from alignment import orth,normalize
import numpy as np,time,json
from pathlib import Path
import hashlib

def panel(seed,d,k,frac,eps,n=128,m=256):
    rng=np.random.default_rng(seed)
    q=orth(rng,d); r=orth(rng,d); x=q[:k]; y=x@r
    obs=y+normalize(rng.normal(size=y.shape))*rng.uniform(0,eps,size=(k,1))
    c=normalize(rng.normal(size=(m,d))); target=c@r
    qq=rng.normal(size=(n,d)); p=(qq@x.T)@x; z=qq-p
    queries=normalize(normalize(p)*np.sqrt(frac)+normalize(z)*np.sqrt(1-frac)) if k<d else normalize(qq)
    actual=queries@c.T; truth=actual.argmax(1)
    a=queries@x.T; by=obs@target.T; mid=a@by
    l=np.sqrt(np.maximum(0,1-np.sum(a*a,axis=1)))
    epsa=eps*np.sum(np.abs(a),axis=1)
    b_lower=np.clip(np.linalg.norm(by,axis=0)-eps*np.sqrt(k),0,1)
    rr=np.sqrt(np.maximum(0,1-b_lower*b_lower))
    rad=epsa[:,None]+l[:,None]*rr[None,:]
    lo=mid-rad; hi=mid+rad; ix=np.arange(n); pred=mid.argmax(1)
    unresolved=hi>=lo[ix,pred,None]-1e-9; unresolved[ix,pred]=False
    def read(gated):
        accept=np.empty(n,dtype=bool); pairs=0
        start=time.perf_counter()
        for j in range(n):
            mask=np.flatnonzero(unresolved[j]) if gated else np.delete(np.arange(m),pred[j])
            pairs+=len(mask)
            dif=target[pred[j]]-target[mask]
            ob=by[:,pred[j],None]-by[:,mask]
            dn=np.linalg.norm(dif,axis=1)
            proj_lower=np.maximum(np.linalg.norm(ob,axis=0)-eps*np.sqrt(k)*dn,0)
            rem=np.sqrt(np.maximum(dn*dn-proj_lower**2,0))
            pair_rad=epsa[j]*dn+l[j]*rem
            lower=(mid[j,pred[j]]-mid[j,mask])-pair_rad
            # identical hybrid certificate in both modes.
            accept[j]=np.all((lower>1e-9)|(~unresolved[j,mask]))
        return accept,pairs,(time.perf_counter()-start)*1e3
    full,count_full,ms_full=read(False)
    gated,count_gated,ms_gated=read(True)
    assert np.array_equal(full,gated)
    wrong=int((gated&(pred!=truth)).sum())
    assert wrong==0
    return dict(seed=seed,d=d,k=k,frac=frac,eps=eps,n=n,m=m,accepted=int(gated.sum()),wrong=wrong,
        full_count=count_full,gated_count=count_gated,ms_full=ms_full,ms_gated=ms_gated)
if __name__=="__main__":
    rows=[]
    for seed in range(4):
        for d in [16,64]:
            for k in [d//4,d//2,3*d//4,d]:
                for f in [.25,.75,1.]:
                    for e in [0.,.005,.03]:
                        rows.append(panel(20270302+seed,d,k,f,e))
    out={"protocol":"A03","source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"panels":rows}
    Path("a03_result.json").write_text(json.dumps(out,indent=2))
    for e in [0.,.005,.03]:
        sel=[r for r in rows if r['eps']==e]
        print(e,{k:sum(r[k] for r in sel) for k in ['n','accepted','wrong','full_count','gated_count','ms_full','ms_gated']})
