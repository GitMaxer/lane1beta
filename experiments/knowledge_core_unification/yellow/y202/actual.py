"""Actual qualified native W/read block attribution with exact subset Shapley."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y160"))
from factorial import load,score,margin
BLOCKS=(("afferent",0,64),("history",64,128),("transition",128,384),("population",384,512),("rate",512,516))
def req(v,m):
 if not v:raise RuntimeError(m)
def open_arm(seed,folder,stem):
 p=ROOT/folder/"evidence"/stem
 return load(Path(str(p)+".native.parts.json"),Path(str(p)+".archive.json"),Path(str(p)+".chain.json"),seed)
def attribution(W,A,B,t):
 base=score(W,A);final=score(W,B)
 diff=B-A;d=[]
 for name,l,h in BLOCKS:
  X=diff[:,l:h];out=np.empty_like(base)
  for lo in range(0,W.shape[1],4096):
   hi=min(lo+4096,W.shape[1]);out[:,lo:hi]=X@W.numpy()[l:h,lo:hi].astype(np.float64)
  d.append(out)
 req(np.max(np.abs(base+sum(d)-final))<1e-10,"exact block decomposition of endpoint scores")
 M={}
 for mask in range(32):
  s=base.copy()
  for i in range(5):
   if mask>>i&1:s+=d[i]
  M[mask]=(margin(s,t),s.argmax(1)==t)
 req(np.max(np.abs(M[31][0]-margin(final,t)))<1e-10 and np.array_equal(M[31][1],final.argmax(1)==t),"exact full endpoint result")
 values=np.zeros((len(t),5))
 for i in range(5):
  for mask in range(32):
   if mask>>i&1:continue
   n=mask.bit_count();f=math.factorial(n)*math.factorial(4-n)/math.factorial(5)
   values[:,i]+=f*(M[mask|1<<i][0]-M[mask][0])
 req(np.max(np.abs(values.sum(1)-(M[31][0]-M[0][0])))<1e-10,"exact Shapley efficiency")
 return dict(mean_margin_delta=float((M[31][0]-M[0][0]).mean()),start_correct=int(M[0][1].sum()),end_correct=int(M[31][1].sum()),mean_shapley=values.mean(0).tolist(),mean_abs_shapley=np.abs(values).mean(0).tolist(),individual_correct={name:int(M[1<<i][1].sum())for i,(name,_,_)in enumerate(BLOCKS)},all_except_correct={name:int(M[31^(1<<i)][1].sum())for i,(name,_,_)in enumerate(BLOCKS)},per_case=values.tolist(),margins_start=M[0][0].tolist(),margins_end=M[31][0].tolist())
def compare(seed,aa,bb,A,B):
 req(A["W0_sha"]==B["W0_sha"]and A["source_keys"]==B["source_keys"]and A["held_keys"]==B["held_keys"]and np.array_equal(A["source_target"],B["source_target"])and np.array_equal(A["held_target"],B["held_target"])and np.array_equal(A["Q"],B["Q"])and np.array_equal(A["Hb"],B["Hb"]),"exact source and held endpoints")
 def blocks(X,Y):
  dx=Y-X;energy=(dx**2).sum()
  req(energy>0,"observed nonidentical feature trajectories")
  return {name:dict(frac=float((dx[:,l:h]**2).sum()/energy),exact_rows=int(np.all(dx[:,l:h]==0,axis=1).sum()),mean_l2=float(np.linalg.norm(dx[:,l:h],axis=1).mean()))for name,l,h in BLOCKS}
 keys=sorted(set(A["teacher"])&set(B["teacher"]));ta=np.stack([A["teacher"][k]["x"]for k in keys]);tb=np.stack([B["teacher"][k]["x"]for k in keys])
 for k in keys:req(A["teacher"][k]["target"]==B["teacher"][k]["target"],"same actual teacher source")
 held=blocks(A["Hf"],B["Hf"]);teacher={p:blocks(ta[[k[1]==p for k in keys]],tb[[k[1]==p for k in keys]])for p in (0,1)}
 w={}
 for k,o in [(aa,A),(bb,B)]:
  w[k]=attribution(o["W"],A["Hf"],B["Hf"],A["held_target"])
 req(w[aa]["start_correct"]==A["actual_first"]and w[bb]["end_correct"]==B["actual_first"],"exact native diagonal winners")
 return dict(seed=seed,first=aa,second=bb,raw_hashes=[A["raw_sha256"],B["raw_sha256"]],W0_sha=A["W0_sha"],actual_complete=[A["actual_exact"],B["actual_exact"]],actual_EOS=[A["actual_EOS"],B["actual_EOS"]],teacher_rows=len(keys),keys=A["held_keys"],teacher_blocks=teacher,held_blocks=held,weight_endpoints=w,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
 for seed in (3803,3809):
  S=open_arm(seed,"y108",f"{seed}-stock");F=open_arm(seed,"y151",f"{seed}-historical_sorted")
  out.append(compare(seed,"stock","forward",S,F))
  if seed==3809:
   R=open_arm(seed,"y151",f"{seed}-historical_reverse");out.append(compare(seed,"forward","reverse",F,R))
 with a.out.open("x")as f:json.dump(out,f,sort_keys=True,indent=2);f.write("\n")
 for v in out:
  print(v["seed"],v["first"],v["second"],"teacher",v["teacher_blocks"],"held",v["held_blocks"])
  for k,o in v["weight_endpoints"].items():print(k,o["start_correct"],o["end_correct"],o["mean_shapley"],o["individual_correct"])
if __name__=="__main__":main()
