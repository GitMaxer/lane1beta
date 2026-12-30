#!/usr/bin/env python3
"""CPU arithmetic microbenchmark only; full-vocab identical guard decisions."""
import json,time,statistics,argparse
from pathlib import Path
import torch
from local_margin_credit import guarded_scale
from sparse_guarded import sparse_guarded_scale

def run():
 torch.set_num_threads(1);g=torch.Generator().manual_seed(9411);out=[]
 for n in (8,32,64):
  for k in (8,32,128):
   v=50257;s=torch.randn(n,v,generator=g);y=torch.argmax(s,dim=1);proj=torch.randn(n,dtype=torch.float64,generator=g);h=torch.zeros(v,dtype=torch.float64);ix=torch.randperm(v,generator=g)[:k];h[ix]=torch.randn(k,dtype=torch.float64,generator=g)
   # Ensure an explicitly touched old winner as well as untouched winners.
   h[y[0]]=0.15;changed=int((h!=0).sum());r1=guarded_scale(s,y,proj,h);r2=sparse_guarded_scale(s,y,proj,h);assert r1[0]==r2[0]and torch.equal(r1[1],r2[1])and torch.equal(r1[2],r2[2])
   times=[[],[]];fn=(guarded_scale,sparse_guarded_scale)
   for _ in range(2):
    for f in fn:f(s,y,proj,h)
   for j in range(15):
    for i in ((0,1)if j%2==0 else(1,0)):
     t=time.perf_counter();z=fn[i](s,y,proj,h);times[i].append(1000*(time.perf_counter()-t));assert z[0]==r1[0]
   a,b=map(statistics.median,times);out.append(dict(rows=n,vocab=v,changed=changed,alpha=r1[0],exact=True,dense_ms=a,sparse_ms=b,ratio=a/b,dense_slope_elements=n*v,reduced_slope_elements=n*(changed+1)))
 return dict(seed=9411,threads=torch.get_num_threads(),torch_version=torch.__version__,iterations=15,measurement='synthetic CPU guard arithmetic only; unchanged full score matrix and exact decisions; not native system latency or energy',cases=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2)+'\n')
