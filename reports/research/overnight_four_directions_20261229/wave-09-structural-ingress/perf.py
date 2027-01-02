import argparse,json,statistics,time
from pathlib import Path
import numpy as np
import torch
from probe import core,thash,PIN,ASSETS
from layout import view
from detail import detail_residual
from detail_fast import detail_residual as fast
from position import SignedPowers
from ziwago.cognition.language.query_preparation import ORDERED_BINDING_SEED
def bench(f):
 samples=[]
 for _ in range(3):
  b=time.perf_counter();f();samples.append(1000*(time.perf_counter()-b))
 return dict(samples_ms=samples,median_ms=statistics.median(samples))
def run(a):
 torch.set_num_threads(1);c=core(a,115)
 rng=np.random.default_rng(ORDERED_BINDING_SEED);p=rng.permutation(64);s=rng.choice([-1.,1.],64);x=rng.normal(size=64)
 powers=SignedPowers(p,s)
 def slow(v,n):
  for _ in range(n):v=v[p]*s
  return v
 counts=[0,1,2,7,16,63,64,127,255,512,1024,4096]
 assert all(np.array_equal(slow(x,n),powers.apply(x,n)) for n in counts)
 ops={"slow":bench(lambda:[slow(x,n) for n in counts]),"fast":bench(lambda:[powers.apply(x,n) for n in counts])}
 rows=[]
 for n in (16,64,256):
  text=('reference archive\tvalue: '+ 'record item  number\n')*n
  ids=view(c,text)['ids'];native=c.compute_stimulus_vec64(c.encode_text(text))
  def f():return detail_residual(c,ids,native)
  def g():return fast(c,ids,native)
  u,ur=f();v,vr=g();assert thash(u)==thash(v) and ur==vr
  row=dict(repeats=n,tokens=len(ids),events=ur['events'],reference=bench(f),fast=bench(g),exact=True)
  rows.append(row);print(row,flush=True)
 a.out.write_text(json.dumps(dict(source=PIN,asset_sha256=ASSETS,position_cases=len(counts),operator=ops,rows=rows),indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
