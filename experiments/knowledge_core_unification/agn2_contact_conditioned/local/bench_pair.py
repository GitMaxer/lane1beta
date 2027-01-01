from pathlib import Path
import argparse,json,time,statistics,numpy as np
from contact_pair import ContactProjector,project_pair,same_frame

def panel(seed,density,budget,n):
 rng=np.random.default_rng(seed);mask=(np.arange(7)[:,None]==rng.permutation(np.arange(64)%7));p=ContactProjector(mask,seed+7);xs=[]
 for _ in range(n):
  x=rng.normal(size=(7,64)).astype(np.float32);support=np.zeros_like(x,bool)
  for b in range(7):support[b,rng.choice(64,density,replace=False)]=True
  x*=support;active=rng.random(7)>.15;e=rng.uniform(0,1,size=7);xs.append((x,active,e))
 def ref(q):x,ac,e=q;return p.project(x,active=ac,energy=e,budget=budget,mode='balanced'),p.project(x,active=ac,energy=e,budget=budget,mode='flat')
 def fast(q):x,ac,e=q;return project_pair(p,x,active=ac,energy=e,budget=budget)
 for q in xs:
  if not all(same_frame(a,b) for a,b in zip(ref(q),fast(q),strict=True)):raise RuntimeError('frame parity')
 t={'reference':[],'fused':[]};fns={'reference':ref,'fused':fast}
 for q in xs:
  order=('reference','fused') if rng.integers(2) else ('fused','reference')
  for m in order:
   start=time.perf_counter_ns();fns[m](q);t[m].append(time.perf_counter_ns()-start)
 return dict(seed=seed,density=density,budget=budget,n=n,exact_pairs=n,median_ref_ns=statistics.median(t['reference']),median_fused_ns=statistics.median(t['fused']),p90_ref_ns=float(np.quantile(t['reference'],.9)),p90_fused_ns=float(np.quantile(t['fused'],.9)))
def run(seeds,n):return dict(records=[panel(s,d,b,n) for s in seeds for d in (8,64) for b in (0,24,64)],scope='CPU wall latency, paired per-frame alternating order; exact actual ContactFrame receipts, no native physical ticks or energy claim')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[17941,17943,17947,17951,17953,17957]);p.add_argument('--n',type=int,default=128);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(a.seeds,a.n),indent=2,allow_nan=False))
