"""Actual native donor W0+teacher inputs; detached dynamic CE/order controls."""
import argparse,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y160"))
from factorial import load,sha,dec,score,margin,selected
import margin_guard as mg
from ziwago.organism.trainer_handoff import data_sha256
def req(v,m):
 if not v:raise RuntimeError(m)
def run():
 p=ROOT/"y151"/"evidence"/"3809-historical_reverse"
 man=Path(str(p)+".native.parts.json");rec=Path(str(p)+".archive.json");proof=Path(str(p)+".chain.json")
 donor=load(man,rec,proof,3809)
 W0=torch.empty((516,50257),dtype=torch.float32);end=0;sel=None
 for d in selected(man,rec,lambda d:d["stage"]in("full_projector_chunk","selection")):
  if d["stage"]=="selection":sel=d
  else:
   req(d["left"]==end,"ordered full native W0");W0[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
 req(end==50257 and sha(W0.numpy())==donor["W0_sha"] and sel and len(sel["chosen"])==12,"exact reverse donor W0 and acquired source order")
 E=donor["teacher"];rev=sel["chosen"];greedy=sel["original_order"];forward=[s for pair in zip(*[sorted(s for s in rev if int(s.split("-")[1])==c)for c in (0,1)])for s in pair]
 req(set(rev)==set(greedy)==set(forward) and set(E)=={(s,p)for s in rev for p in (0,1)},"exact complete acquired teacher inventory")
 tile=max(1,(4<<20)//(4*W0.shape[1]))
 def one(name,order,check=False):
  W=W0.clone();bank={};stage=[]
  for sid in order:
   for pos in (0,1):
    row=E[sid,pos];x=torch.from_numpy(row["x"].astype(np.float32));target=row["target"];g=row["g"]
    actual=x@W;e=-torch.softmax(actual,dim=0);e[target]+=1.
    z=x
    if pos==1 and bank:
     X=torch.stack([r[0]for r in bank.values()]).double();cols=[r[1]for r in bank.values()]
     before=(X*(W[:,cols].double()-W[:,50256:50257].double()).T).sum(1)
     floor=before.clamp(min=0.,max=mg.FLOOR);eligible=before>0;coeff=g*(e[cols].double()-e[50256].double());A=coeff[:,None]*X
     z,_=mg.project(x,A[eligible],(floor-before)[eligible])
    if check:
     req(np.array_equal(e.numpy(),row["e"].astype(np.float32)),"donor actual CE mismatch at "+sid+"/"+str(pos))
     req(np.array_equal(z.numpy(),row["z"].astype(np.float32)),"donor actual projected mismatch at "+sid+"/"+str(pos))
    for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=g)
    if pos==0:bank[sid]=(x.detach().clone(),target)
    stage.append(dict(source=sid,position=pos,weight_sha=sha(W.numpy())))
  if check:req(stage[-1]["weight_sha"]==donor["W1_sha"],"donor reverse final W must reproduce exact native")
  source=score(W,donor["Q"]);held=score(W,donor["Hf"]);m=margin(source,donor["source_target"]);hm=margin(held,donor["held_target"])
  return dict(arm=name,order=order,native_donor_exact=check,final_W=stage[-1]["weight_sha"],source_recognized=int((m>0).sum()),source_mean_margin=float(m.mean()),source_margins=m.tolist(),detached_fixed_held_first_correct=int((hm>0).sum()),held_mean_margin=float(hm.mean()),held_margins=hm.tolist(),native_original_reverse_complete=donor["actual_exact"],stages=stage,execution_permitted=False)
 R=[one("reverse_donor",rev,True),one("forward",forward),one("greedy",greedy)]
 for seed in range(4510,4518):
  rng=random.Random(seed);g=[[s for s in rev if int(s.split("-")[1])==c]for c in (0,1)]
  for q in g:rng.shuffle(q)
  order=[s for q in zip(*g)for s in q];R.append(one(f"balanced_random_{seed}",order))
 return dict(donor_raw_sha=donor["raw_sha256"],W0=donor["W0_sha"],native_reverse_W1=donor["W1_sha"],source_ids=donor["source_keys"],held_ids=donor["held_keys"],results=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run()
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 for x in r["results"]:print({k:v for k,v in x.items()if k in ("arm","native_donor_exact","source_recognized","source_mean_margin","detached_fixed_held_first_correct","held_mean_margin")})
if __name__=="__main__":main()
