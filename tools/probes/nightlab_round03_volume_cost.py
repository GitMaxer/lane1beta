"""CPU isolated microbenchmark on original and candidate owner source files."""
import importlib.util,sys,time,statistics,json,torch
from pathlib import Path

def load(name,dir):
 p=Path(dir)/'ziwago/chemistry/volume.py';spec=importlib.util.spec_from_file_location('ziwago.chemistry.'+name,p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m.VolumeTransmission

def main():
 torch.set_num_threads(2);old=load('baseline_r03',sys.argv[1]);new=load('candidate_r03',sys.argv[2]);g=torch.Generator().manual_seed(7);rows=[]
 for b in (1,3):
  for emission in (False,True):
   x=torch.rand(b,16384,generator=g) if emission else torch.zeros(b,16384);sp=(torch.rand(b,16384,generator=g)>.95).float()
   owners=(old(16384),new(16384));ms=[[],[]]
   for v in owners:
    for _ in range(10):v.step(x,sp)
   for i in range(12):
    for j in ((0,1) if i%2==0 else (1,0)):
     start=time.perf_counter()
     for _ in range(30):owners[j].step(x,sp)
     ms[j].append((time.perf_counter()-start)*1000/30)
   for key in ('no','h2s','ecb_field','attract_dur','last_eject'):assert torch.equal(getattr(owners[0],key),getattr(owners[1],key))
   rows.append(dict(batch=b,emission=emission,base_ms=statistics.median(ms[0]),candidate_ms=statistics.median(ms[1]),pair_ratio_median=statistics.median(b/a for a,b in zip(*ms)),base_samples=ms[0],candidate_samples=ms[1]))
 print(json.dumps(rows,sort_keys=True,indent=2))
if __name__=='__main__':main()
