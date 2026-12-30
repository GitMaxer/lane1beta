"""Actual archived same-state pure floor-cap parity, not native alternate run."""
import argparse,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("y192_trajectory",ROOT/"y192"/"trajectory.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from audit_chain import independent_cap as floor_cap
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 original=mod.floor_cap;count=[0]
 def check(S,D,y,eligible,f):
  x=original(S,D,y,eligible,f);z=floor_cap(S,D,y,eligible,f);assert x==z;count[0]+=1
  return z
 mod.floor_cap=check
 prior=json.loads((ROOT/"y192"/"actual.json").read_text());R=[]
 for seed in(3803,3809):
  for mode,folder,stem in (("stock","y108",f"{seed}-stock"),("sorted","y151",f"{seed}-historical_sorted")):
   v=mod.run(folder,stem);old=next(r[mode]for r in prior if r["seed"]==seed)
   assert v["raw_sha256"]==old["raw_sha256"]and len(v["updates"])==len(old["updates"])and v["clone"]==old["clone"]
   assert all(x["floors"]==y["floors"]and x["weight_before"]==y["weight_before"]and x["weight_after"]==y["weight_after"]for x,y in zip(v["updates"],old["updates"]))
   R.append(dict(seed=seed,arm=mode,actual_updates=len(v["updates"]),raw_sha256=v["raw_sha256"],all_floor_decisions_exact=True,clone_sha_exact=v["clone"]is not None,execution_permitted=False))
 with a.out.open("x")as f:json.dump(dict(cohorts=R,exact_scalar_decisions=count[0],execution_permitted=False),f,sort_keys=True,indent=2);f.write("\n")
 print(R,"decisions",count[0])
if __name__=="__main__":main()
