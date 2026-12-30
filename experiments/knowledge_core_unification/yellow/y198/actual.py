"""Actual archive parity and immediate component-only paired scratch benchmark."""
import argparse,importlib.util,json,sys,time,tracemalloc,statistics
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y176"),str(ROOT/"y171")]
spec=importlib.util.spec_from_file_location("y171_actual",ROOT/"y171"/"actual.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from score_once import colnorm
from qualified_read.certificate import bounds
from summary import summary_bounds
def run(seed):
 W,Q,payload=mod.load(seed,include_original=True);wn=colnorm(W)
 rows=[(b.numpy(),d.numpy(),e,(b+d).numpy(),((b+d)@W).numpy(),W.numpy(),wn)for k,s,b,d,e,x,orig_winner,orig in Q]
 def original():
  out=[]
  for a in rows:
   x=bounds(*a);x.pop("bound");out.append(x)
  return out
 def candidate():return [summary_bounds(*r)for r in rows]
 assert original()==candidate()
 times=[[],[]];peaks=[[],[]]
 for i in range(9):
  for j in (range(2)if i%2==0 else (1,0)):
   f=(original,candidate)[j];t=time.perf_counter();x=f();times[j].append(time.perf_counter()-t);del x
 for j,f in enumerate((original,candidate)):
  for _ in range(3):
   tracemalloc.start();f();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();peaks[j].append(peak)
 o,c=map(statistics.median,times)
 return dict(seed=seed,records=len(rows),scalar_certificate_exact=True,original_s=o,candidate_s=c,speedup=o/c,peak_original=statistics.median(peaks[0]),peak_candidate=statistics.median(peaks[1]),times=times,peaks=peaks,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=[run(s)for s in(3803,3809)]
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r)
if __name__=="__main__":main()
