import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
import json,time,sys,hashlib
from pathlib import Path

def orth(rng,d):
    q,r=np.linalg.qr(rng.normal(size=(d,d)))
    return q*np.sign(np.diag(r))

def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-14)

def panel(seed,d,k,frac,noise,n=128,m=256):
    rng=np.random.default_rng(seed)
    q=orth(rng,d); r=orth(rng,d); x=q[:k]; y=x@r
    if noise: y=y+noise*rng.normal(size=y.shape)/np.sqrt(d)
    u,s,vt=np.linalg.svd(x.T@y,full_matrices=True)
    U=u[:,:k]; V=vt[:k,:].T
    # Fresh candidate/query panel; answer is latent exact geometric nearest-neighbor.
    c=normalize(rng.normal(size=(m,d)))
    target=c@r
    qq=rng.normal(size=(n,d)); p=(qq@q[:k].T)@q[:k]
    z=qq-p
    queries=normalize(normalize(p)*np.sqrt(frac)+normalize(z)*np.sqrt(1-frac)) if k<d else normalize(qq)
    actual=queries@c.T
    truth=actual.argmax(1)
    t0=time.perf_counter()
    partial=(queries@U)@(target@V).T
    left=np.sqrt(np.maximum(0,1-np.sum((queries@U)**2,axis=1)))
    right=np.sqrt(np.maximum(0,1-np.sum((target@V)**2,axis=1)))
    err=left[:,None]*right[None,:]
    lo=partial-err; hi=partial+err
    pred=lo.argmax(1); ix=np.arange(n)
    upper_others=hi.copy(); upper_others[ix,pred]=-np.inf
    accepted=lo[ix,pred] > upper_others.max(1)+1e-9
    elapsed=time.perf_counter()-t0
    full=(queries@(u@vt))@target.T
    return dict(seed=seed,d=d,k=k,known_fraction=frac,anchor_noise=noise,n=n,
        forced_full_correct=int((full.argmax(1)==truth).sum()),projected_correct=int((partial.argmax(1)==truth).sum()),
        accepted=int(accepted.sum()),certified_correct=int((accepted&(pred==truth)).sum()),certified_wrong=int((accepted&(pred!=truth)).sum()),
        interval_violations=int(((actual<lo-1e-9)|(actual>hi+1e-9)).sum()),
        max_bound_excess=float(np.maximum(actual-hi,lo-actual).max()),
        anchor_fit_rmse=float(np.sqrt(np.mean((x@(u@vt)-y)**2))),elapsed_ms=elapsed*1000)
def main():
    large="--large" in sys.argv
    seeds=range(16 if large else 4)
    dims=[16,64,256] if large else [16,64]
    panels=[]
    start=time.time()
    for seed in seeds:
        for d in dims:
            for k in sorted(set([d//4,d//2,3*d//4,d])):
                for frac in [0.25,0.75,1.0]:
                    for noise in [0.,.03]:
                        rows=panel(20270102+seed,d,k,frac,noise,n=256 if large else 128,m=1024 if large else 256)
                        panels.append(rows)
    noiseless=[p for p in panels if p["anchor_noise"]==0]
    assert sum(p["interval_violations"] for p in noiseless)==0
    assert sum(p["certified_wrong"] for p in noiseless)==0
    assert all(p["accepted"]==p["n"] for p in noiseless if p["k"]==p["d"])
    result=dict(protocol="A01",backend="numpy_cpu",numpy=np.__version__,large=large,seconds=time.time()-start,
                panels=panels,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out=Path("a01_result.json"); out.write_text(json.dumps(result,indent=2))
    for noise in [0.,.03]:
        sel=[p for p in panels if p["anchor_noise"]==noise and p["k"]<p["d"]]
        print("partial anchor",noise,{x:sum(p[x] for p in sel) for x in ["n","forced_full_correct","projected_correct","accepted","certified_correct","certified_wrong","interval_violations"]})
    print("seconds",result["seconds"],"panels",len(panels))
if __name__=="__main__":main()
