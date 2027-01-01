"""Actual full-W per-position historical read margin trajectory, post-hoc."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from diagnose import sha,dec,score,margin
def run(path):
 H=hashlib.sha256();W=None;end=0;anchor=None;pending=None;latest=None;pr={};P=None;Q=None;targets=None;keys=None;S=None;initial=None;updates=[];t=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   if W is None:W=torch.empty((516,50257),dtype=torch.float32)
   assert d["left"]==end and d["right"]==min(end+4096,50257)
   W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="all_rival_probe":
   assert d["kind"]=="actual_current_training_probe" and d["source"]not in pr
   pr[d["source"]]=dict(x=dec(d["feature"]).astype(np.float64),target=d["target"],row=d["row"])
  elif st=="projector_chain_anchor":
   assert end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W)and len(pr)==36
   anchor=d;keys=sorted(pr);Q=np.stack([pr[k]["x"]for k in keys]);targets=np.array([pr[k]["target"]for k in keys]);S=score(W,Q);initial=margin(S,targets).copy()
  elif st=="margin_guard" and anchor is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP")
   assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"] and pending is None
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   wb=sha(W.numpy());assert wb==d["teacher_w_before"]
   z=torch.from_numpy(dec(d["projected"]));g=d["gain"];m=margin(S,targets);pred=margin(S+g*np.outer(Q@z.double().numpy(),e.numpy().astype(np.float64)),targets)
   tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=g)
   pending=(d["lesson_id"],d["role"],wb,sha(W.numpy()))
   A=score(W,Q);after=margin(A,targets);delta=float(np.max(np.abs(after-pred)));assert delta<3e-5
   R=[]
   for i,k in enumerate(keys):
    floor=min(max(m[i],0.),.05)
    R.append(dict(source=k,own=k==sid,before=float(m[i]),after=float(after[i]),floor=float(floor),floor_loss=bool(m[i]>0 and after[i]<floor-3e-5),crossing=bool(m[i]>0 and after[i]<=0),recovered=bool(m[i]<=0 and after[i]>0)))
   updates.append(dict(lesson_id=d["lesson_id"],source=sid,role=d["role"],records=R,rounding_max_delta=delta,weight_before=wb,weight_after=pending[-1]))
   S=A
  elif st=="writer" and anchor is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W.numpy())
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and anchor and pending is None and len(updates)>0
 final=margin(S,targets)
 return dict(status="EXACT_ACTUAL_LOCAL_POSITION_TRAJECTORY",raw_sha256=H.hexdigest(),seed=t["seed"],arm=t["arm"],source_keys=keys,initial=initial.tolist(),final=final.tolist(),updates=updates,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=[run(path)for path in a.raw]
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 for v in r:
  U=v["updates"];print(v["arm"],{role:{k:sum(r[k] for u in U if u["role"]==role for r in u["records"]if not r["own"])for k in ("floor_loss","crossing","recovered")}for role in ("ONSET","STOP")},'own crossings',sum(r["crossing"]for u in U for r in u["records"]if r["own"]), 'final losses',[k for k,a,b in zip(v["source_keys"],v["initial"],v["final"])if a>0 and b<=0],flush=True)
if __name__=="__main__":main()
