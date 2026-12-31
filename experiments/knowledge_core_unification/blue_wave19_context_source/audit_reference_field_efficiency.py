"""Exact current-source fields, count posterior calls and walltime (CPU)."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .fixture import design,source_fixture
from .factor_frame import features,NAMES,SIMPLEX
from .context_reference_lease import compile,fields,ALL
from .revision_reserve import compile as compile_reserve,fields as reserve_fields
from .signed_reserve import FIT

def audit(seed):
 _,s,_,_=design(seed);M,C,_,_=source_fixture(seed+17000);g=tuple(c[2]for c in C);L=compile(s,g,seed);R=compile_reserve(s,FIT,g,seed)
 original=s.posterior;counter=[0]
 def counted(k):counter[0]+=1;return original(k)
 s.posterior=counted
 try:
  def stock(lease,k):
   v=dict(zip(NAMES,features(s,k),strict=True));p=np.asarray(s.posterior(k));v['source_context_delta']=(p-np.asarray(dict(lease.references)[k[:2]]))@SIMPLEX;return v
  modes={'old_reference':lambda k:stock(L,k),'new_reference':lambda k:fields(s,L,k),'old_reserve':lambda k:stock(R,k),'new_reserve':lambda k:reserve_fields(s,R,k)};receipts={};vals={}
  for name,fn in modes.items():
   counter[0]=0;t=time.perf_counter();vals[name]=[fn(k)for k in ALL];receipts[name]=dict(calls=counter[0],ms=(time.perf_counter()-t)*1000)
  for typ in ('reference','reserve'):
   assert all(np.array_equal(a[n],b[n])for a,b in zip(vals['old_'+typ],vals['new_'+typ])for n in NAMES)
  return dict(seed=seed,tuples=27,fields=27*7,exact=True,receipts=receipts,native_ticks=0)
 finally:s.posterior=original
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[11303,11311]);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
 for seed in a.seeds:rows.append(audit(seed));print(rows[-1],flush=True);a.out.write_text(json.dumps(rows,indent=2)+'\n')
