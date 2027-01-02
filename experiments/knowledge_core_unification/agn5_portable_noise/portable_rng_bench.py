"""Device parity and basic distribution checks for portable background RNG.
No physical ticks in this detached arithmetic stress test.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from portable_background import uniform,sample
from blue_contact_native.upstream.native_adapter import digest

def run(n,seed):
 if not torch.cuda.is_available():raise RuntimeError('real CUDA unavailable')
 rows=[]
 for z in range(4):
    a=uniform((n,),seed,z,42,'cpu');b=uniform((n,),seed,z,42,'cuda').cpu();a2=uniform((n,),seed,z,43,'cpu');
    if not torch.equal(a,b):raise RuntimeError('device uniform mismatch')
    count=int((a<.012).sum());bins=torch.histc(a,bins=32,min=0,max=1);ac=a.numpy().astype(float);bc=a2.numpy().astype(float);r=np.corrcoef(ac[:-1],ac[1:])[0,1];tr=np.corrcoef(ac,bc)[0,1];
    rows.append(dict(zone=z,n=n,exact=True,hash=digest(a),mean=float(a.mean()),variance=float(a.var(unbiased=False)),rate_count=count,max_bin_fraction=float((bins/(n/32)-1).abs().max()),adjacent_correlation=float(r),cross_tick_correlation=float(tr),distinct_tick_hash=digest(a)!=digest(a2)))
 return dict(seed=seed,n=n,states=rows,torch_version=torch.__version__,cuda_name=torch.cuda.get_device_name(0),actual_ticks=0)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=19017);p.add_argument('--n',type=int,default=262144);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.n,a.seed);a.output.write_text(json.dumps(r,allow_nan=False,indent=2));print(json.dumps(r),flush=True)
