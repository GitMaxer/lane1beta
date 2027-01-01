"""CPU arithmetic timing only; no native tick and no inference result."""
import argparse,json,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
import numpy as np
from goa import BranchGOA,Receipt
from blue_contact_native.upstream.contact_transport import ContactProjector
from blue_contact_native.native_contact import Tissue,contact_mask,arr
from run import panel,source

def run(seed):
 c,k=panel(seed);x,_=source(seed,c,k['A']);t=Tissue(seed,1);p=ContactProjector(contact_mask(t.tree),seed+21);m=BranchGOA(p,arr(t.tree.w_syn),str(seed),'structural',seed+900)
 for i in range(len(x)//2):m.observe(Receipt(str(seed),i+1,x[2*i:2*i+2],str(i),np.ones(7),np.zeros(7,bool)))
 m.settle_epoch();f={'stock':lambda v:p.project(v,budget=64).branch_values,'explicit':lambda v:p.project(m.rotate(v),budget=64).branch_values,'fused':m.fused_full_budget}
 parity=max(float(np.max(abs(f['explicit'](v)-f['fused'](v)))) for v in x);times={a:[] for a in f};rng=np.random.default_rng(seed);runs=12
 for _ in range(runs):
  for a in rng.permutation(list(f)):
   t0=time.perf_counter_ns()
   for v in x:f[a](v)
   times[a].append((time.perf_counter_ns()-t0)/len(x))
 return dict(seed=seed,frames=len(x),replicates=runs,exact_abs_max=parity,median_ns={a:float(np.median(v)) for a,v in times.items()},all_ns=times,scope='CPU python arithmetic, actual native mask/projector and AGN fields, no native ticks; fused full budget unity energy only')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(18053),indent=2))
