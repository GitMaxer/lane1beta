"""Actual CPU/Tesla (if allocated) comparison of equivalent dense and factored
synthetic cross-space operator. No native weights/data. No forced GPU claim."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch,time,json,hashlib
from pathlib import Path
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False

def measure(fn,dev,reps=9):
    for _ in range(3):fn()
    if dev=='cuda':torch.cuda.synchronize()
    times=[]
    for _ in range(reps):
        if dev=='cuda':torch.cuda.synchronize()
        t=time.perf_counter();z=fn()
        if dev=='cuda':torch.cuda.synchronize()
        times.append((time.perf_counter()-t)*1e3)
    return z,float(np.median(times))

def diag(out,truth):
    err=np.abs(out-truth)
    win=truth.argmax(axis=1);sel=out.argmax(axis=1)
    sorted_scores=np.sort(truth,axis=1)
    margins=sorted_scores[:,-1]-sorted_scores[:,-2]
    return dict(nq=len(win),mismatch=int(np.sum(win!=sel)),max_abs=float(err.max()),mean_abs=float(err.mean()),min_margin=float(margins.min()),mismatch_large_margin=int(np.sum((win!=sel)&(margins>2*err.max()))))

def bench(seed,d,r,nq,nk,devices):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(nq,d));y=rng.normal(size=(nk,d))
    U=np.linalg.qr(rng.normal(size=(d,r)),mode='reduced')[0];V=np.linalg.qr(rng.normal(size=(d,r)),mode='reduced')[0]
    U=U/np.sqrt(r); B=U@V.T
    truth=(x@U)@(y@V).T
    # Genuine fixed near ties in separate 2-candidate-per-query panel, constructed
    # from independent y0 and source-specific exact scoring direction; not held natural margin.
    base=rng.normal(size=(nq,d)); direction=x@B
    norm2=np.sum(direction*direction,axis=1)
    scales=[0.,1e-8,1e-7,1e-6,1e-5,1e-4]
    delta=np.asarray(scales)[np.arange(nq)%len(scales)]
    y1=base+(delta/norm2)[:,None]*direction
    near=np.stack([base,y1],axis=1)
    tr_near=np.sum(direction[:,None,:]*near,axis=2)
    result={}
    for dev in devices:
      x0=torch.as_tensor(x,dtype=torch.float32,device=dev);y0=torch.as_tensor(y,dtype=torch.float32,device=dev)
      u=torch.as_tensor(U,dtype=torch.float32,device=dev);v=torch.as_tensor(V,dtype=torch.float32,device=dev)
      b=torch.as_tensor(B,dtype=torch.float32,device=dev);yn=torch.as_tensor(near,dtype=torch.float32,device=dev)
      def factored():return (x0@u)@(y0@v).T
      def dense():return (x0@b)@y0.T
      qcache=x0@u; kcache=y0@v
      def factored_cached():return qcache@kcache.T
      for method,fn in [('factored',factored),('dense',dense),('factored_cached',factored_cached)]:
        out,ms=measure(fn,dev)
        z=out.cpu().numpy()
        m=diag(z,truth)
        m['median_ms']=ms
        if method=='dense':nv=torch.sum((x0@b)[:,None,:]*yn,axis=-1).cpu().numpy()
        else:nv=torch.sum((x0@u)[:,None,:]*(yn@v),axis=-1).cpu().numpy()
        nearerr=np.abs(nv-tr_near)
        # Exact ties excluded: no unique correct winner.
        nearres={}
        for i,s in enumerate(scales[1:],start=1):
           mask=np.arange(nq)%len(scales)==i
           nearres[str(s)]=dict(n=int(mask.sum()),mismatch=int(np.sum(nv[mask].argmax(axis=1)!=tr_near[mask].argmax(axis=1))),max_abs=float(nearerr[mask].max(initial=0)))
        m['near_ties']=nearres
        result[f'{dev}_{method}']=m
    return dict(seed=seed,d=d,r=r,nq=nq,nk=nk,result=result)

if __name__=='__main__':
    print("SOURCE_SHA256",hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    devices=['cpu']+(['cuda'] if torch.cuda.is_available() else [])
    meta=dict(torch=str(torch.__version__),devices=devices,gpu=torch.cuda.get_device_name(0) if 'cuda' in devices else None,cpu_threads=torch.get_num_threads(),cuda_version=torch.version.cuda)
    print(meta)
    res=[bench(seed,d,r,nq,nk,devices) for seed in [4812,4817,4821] for d in [64,256,512] for r in [2,8] for nq,nk in [(32,128),(256,2048)]]
    Path('/kaggle/working/result.json').write_text(json.dumps(dict(meta=meta,panels=res),indent=2))
    for d in [64,256,512]:
      for nq in [32,256]:
       v=[x['result'] for x in res if x['d']==d and x['nq']==nq]
       print(d,nq,{m:dict(ms=round(float(np.median([a[m]['median_ms'] for a in v])),4),wrong=sum(a[m]['mismatch'] for a in v),n=sum(a[m]['nq'] for a in v),absmax=max(a[m]['max_abs'] for a in v)) for m in v[0]})
