"""Paired actual-receiver bound component timing at fixed W, not live write."""
import argparse,json,sys,time,statistics
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"y160"),str(ROOT/"y211")]
from factorial import load
from numerical import columns
from tracker import tracked_errors,exact_norms,advance
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
 for seed in (3803,3809):
  b=ROOT/"y151/evidence"/f"{seed}-historical_sorted";D=load(Path(str(b)+".native.parts.json"),Path(str(b)+".archive.json"),Path(str(b)+".chain.json"),seed)
  k=sorted(D["teacher"])[-1];t=D["teacher"][k];W=D["W"].numpy();z=t["z"].astype(np.float32);e=t["e"].astype(np.float32);g=t["g"];Q=D["Q"];wn=exact_norms(W)
  a0=columns(W,z,e,g,Q);a1=tracked_errors(wn,z,e,g,Q);assert np.array_equal(a0,a1)
  ts=[[],[],[]]
  for i in range(13):
   for j in (range(3)if i%2==0 else (2,1,0)):
    now=time.perf_counter_ns()
    if j==0:columns(W,z,e,g,Q)
    elif j==1:tracked_errors(wn,z,e,g,Q)
    else:advance(wn,z,e,g)
    ts[j].append((time.perf_counter_ns()-now)/1e6)
  med=list(map(statistics.median,ts));out.append(dict(seed=seed,original_bound_ms=med[0],tracked_bound_ms=med[1],maintenance_ms=med[2],speedup=med[0]/med[1],times=ts,execution_permitted=False))
 with a.out.open("x")as f:json.dump(out,f,sort_keys=True,indent=2);f.write("\n")
 print(out)
if __name__=="__main__":main()
