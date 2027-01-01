import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"y171"))
import importlib.util
spec=importlib.util.spec_from_file_location("y171_actual",ROOT/"y171"/"actual.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);load=mod.load
from score_once import colnorm
from tight import bounds
def run(seed):
 W,Q,payload=load(seed,include_original=True);wn=colnorm(W);rows=[]
 for k,s,b,d,e,x,orig_winner,orig in Q:
  z=b+d;actual=z@W;full=(b+orig)@W;assert int(full.argmax())==orig_winner
  v=bounds(b.numpy(),d.numpy(),e,z.numpy(),actual.numpy(),W.numpy(),wn)
  w=v["winner"];a=actual.numpy().astype(np.float64);f=full.numpy().astype(np.float64)
  delta=np.abs((a[w]-a)-(f[w]-f));bound=v.pop("bound");assert np.all(delta<=bound+1e-7)
  assert not v["tight_cert"]or w==orig_winner
  rows.append(dict(wrapper=k,source=s,original_winner=orig_winner,exact=x,max_observed_margin_error=float(delta.max()),largest_bound_ratio=float(np.max(delta/np.maximum(bound,1e-30))),**v))
 return dict(seed=seed,payload_bytes=payload,rows=rows,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(s)for s in(3803,3809)]
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
 for r in R:
  print(r["seed"],{k:sum(v[k]for v in r["rows"])for k in("global_cert","individual_cert","tight_cert","refined_rivals","remaining_rivals")})
  print([v for v in r["rows"]if not v["global_cert"]])
if __name__=="__main__":main()
