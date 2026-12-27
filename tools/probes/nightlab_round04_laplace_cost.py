"""CPU isolated old/new temporal and actual Dual owner timing; no GPU/G3 claim."""
import importlib.util,sys,time,json,statistics,torch
from pathlib import Path
from ziwago.config import HippocampusCfg

def load(name,file):
 spec=importlib.util.spec_from_file_location('ziwago.memory.'+name,file);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def main():
 torch.set_num_threads(2);base=Path(sys.argv[1])/'ziwago/memory';cand=Path(sys.argv[2])/'ziwago/memory'
 l0=load('laplace_r04_base',base/'laplace.py');l1=load('laplace_r04_candidate',cand/'laplace.py')
 d0=load('dual_r04_base',base/'dual_hippocampus.py');d0._prepare_laplace_step=l0._prepare_laplace_step
 d1=load('dual_r04_candidate',cand/'dual_hippocampus.py');d1._prepare_laplace_step=l1._prepare_laplace_step;d1._temporal_readouts=l1._temporal_readouts
 g=torch.Generator().manual_seed(7);rows=[]
 for b in (1,8):
  a,c=d0.MergedLaplaceBank(512),d1.MergedLaplaceBank(512);x=torch.randn(b,512,generator=g)
  def old():a.step(x);return a.time_cells(),a.context_summary(),a.slow_profile()
  def new():
   (c.alphas,c.state),safe=l1._prepare_laplace_step(c,x,with_readout_bound=True);return l1._temporal_readouts(c.state,safe=safe)
  fs=(old,new)
  for f in fs:
   for _ in range(10):f()
  samples=[[],[]]
  for i in range(12):
   for j in ((0,1) if i%2==0 else (1,0)):
    start=time.perf_counter()
    for _ in range(200):fs[j]()
    samples[j].append((time.perf_counter()-start)*1000/200)
  assert torch.equal(a.state,c.state) and all(torch.equal(u,v) for u,v in zip(old(),new()))
  rows.append(dict(owner='temporal_native_step_readouts',batch=b,base_ms=statistics.median(samples[0]),candidate_ms=statistics.median(samples[1]),pair_ratio_median=statistics.median(y/x for x,y in zip(*samples)),base_samples=samples[0],candidate_samples=samples[1]))
 cfg=HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64)
 a=d0.DualHippocampus(cfg,input_dim=32,seed=5);c=d1.DualHippocampus(cfg,input_dim=32,seed=5)
 x=torch.rand(1,32,generator=g);fs=(lambda:a.tick(x,.8,.1,learn=False),lambda:c.tick(x,.8,.1,learn=False))
 for f in fs:
  for _ in range(10):f()
 samples=[[],[]]
 for i in range(10):
  for j in ((0,1) if i%2==0 else (1,0)):
   start=time.perf_counter()
   for _ in range(20):fs[j]()
   samples[j].append((time.perf_counter()-start)*1000/20)
 assert torch.equal(a.laplace.state,c.laplace.state) and a.tick_n==c.tick_n
 rows.append(dict(owner='dual_tick',batch=1,base_ms=statistics.median(samples[0]),candidate_ms=statistics.median(samples[1]),pair_ratio_median=statistics.median(y/x for x,y in zip(*samples)),base_samples=samples[0],candidate_samples=samples[1]))
 print(json.dumps(rows,sort_keys=True,indent=2))
if __name__=='__main__':main()
