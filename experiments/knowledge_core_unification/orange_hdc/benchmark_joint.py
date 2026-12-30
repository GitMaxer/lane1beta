from __future__ import annotations
import json,time,sys,statistics
from pathlib import Path
import numpy as np
from joint_cleanup import bundle,decode

def codes(r,n,d):return (r.integers(0,2,size=(n,d),dtype=np.int8)*2-1).astype(np.int8)
def run(seed,d,m,key_type,value_type,noise_std):
    rng=np.random.default_rng(seed);v=128
    book=codes(rng,v,d);ident=np.arange(m)//16;role=(np.arange(m)//4)%4;ctx=np.arange(m)%4
    if key_type=='independent':keys=codes(rng,m,d)
    else:
        a=codes(rng,len(set(ident)),d);b=codes(rng,4,d);c=codes(rng,4,d)
        keys=a[ident]*b[role]*c[ctx]
    if value_type=='iid':values=rng.integers(0,v,size=m,dtype=np.int64)
    else:
        offsets=rng.integers(0,v,size=len(set(ident)),dtype=np.int64);values=(offsets[ident]+(role*13+ctx*7))%v
    noise=np.rint(rng.normal(0,noise_std,size=d)).astype(np.int32)if noise_std else None
    b=bundle(keys,book,values,noise)
    t=time.perf_counter();z=decode(keys,book,b);elapsed=time.perf_counter()-t
    pre=int((z['initial']==values).sum());post=int((z['decoded']==values).sum())
    return dict(seed=seed,D=d,M=m,key=key_type,payload=value_type,noise_std=noise_std,pre=pre,post=post,changed=int((z['initial']!=z['decoded']).sum()),initial_energy=z['initial_energy'],final_energy=z['final_energy'],sweeps=z['sweeps'],seconds=elapsed)
if __name__=='__main__':
    out=Path(sys.argv[1]);rows=[]
    for seed in (8801,8803,8807,8811):
      for d in (512,1024,2048):
       for m in (32,64,128,256):
        for k in ('independent','typed'):
         for v in ('iid','correlated'):
          rows.append(run(seed,d,m,k,v,0.))
      for k in ('independent','typed'):
       for v in ('iid','correlated'):rows.append(run(seed,1024,128,k,v,.5))
      out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
    groups={}
    for r in rows:groups.setdefault((r['D'],r['M'],r['key'],r['payload'],r['noise_std']),[]).append(r)
    summary=[dict(D=k[0],M=k[1],key=k[2],payload=k[3],noise_std=k[4],pre=sum(r['pre']for r in rr),post=sum(r['post']for r in rr),total=sum(r['M']for r in rr),wins=sum(r['post']>r['pre']for r in rr),losses=sum(r['post']<r['pre']for r in rr),median_seconds=statistics.median(r['seconds']for r in rr))for k,rr in groups.items()]
    out.write_text(json.dumps(dict(status='complete',rows=rows,summary=summary),indent=2)+'\n')
