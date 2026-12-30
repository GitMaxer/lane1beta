"""Actual native archived training-only snapshots; no held outcomes."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from selection import margins
from selection_many import choose_many
from refine import refine
from verify import check
def unpack(r):
 b=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==r["sha256"]
 return np.frombuffer(b,np.float32).reshape(r["shape"]).astype(np.float64)
def run(path):
 h=hashlib.sha256();hist={};last=None;snap=None;R=[];seed=None;arm=None
 for l in path.open("rb"):
  h.update(l);d=json.loads(l);st=d["stage"]
  if st=="start":seed=d["seed"];arm=d["arm"]
  elif st=="relation_token_result":last=d
  elif st=="margin_guard":
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]!="ONSET");assert last["source"]==sid and last["pos"]==pos and last["eventful"]
   raw=base64.b64decode(last["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==last["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert hashlib.sha256(e.numpy().tobytes()).hexdigest()==d["native_error_sha"]
   hist.setdefault(sid,{})[pos]=(unpack(d["feature"]),unpack(d["projected"]),e.numpy().astype(np.float64),d["gain"],d["target"])
  elif st=="risk_snapshot":
   K=sorted(hist);assert set(K)==set(d["risk"]) and all(0 in v for v in hist.values())
   phase=d.get("phase",2);ctx=[int(s.split("-")[1])for s in K];prior=list(range(2*(phase-1)));q=12//len(prior);complete={s for s in K if set(hist[s])=={0,1}}
   cand=[c["token"]for c in d["candidate_columns"]];M=np.stack([unpack(c["weight"])for c in d["candidate_columns"]],axis=1);X=np.stack([hist[s][0][0]for s in K]);S=X@M;y=np.array([cand.index(hist[s][0][4])for s in K]);m=margins(S,y);assert np.max(np.abs(m-[d["risk"][s]["margin"]for s in K]))<1e-10
   D=np.array([sum(g*np.outer(X@z,e[cand])for _,z,e,g,_ in hist[s].values())for s in K]);greedy=choose_many(K,S,y,D,ctx,prior,q,eligible=complete)
   snap=(S,y,D,K,ctx,prior,q,complete,greedy,phase)
  elif st=="benefit_snapshot":
   S,y,D,K,ctx,prior,q,complete,greedy,phase=snap
   assert d["proposal"]["chosen"]==greedy["chosen"] and abs(d["proposal"]["objective"]-greedy["objective"])<1e-10
   x=refine(S,y,D,K,ctx,prior,q,complete,greedy["chosen"]);x.update(phase=phase,source_count=len(K),missing_stop=len(K)-len(complete),independent=check(S,y,D,K,ctx,prior,q,complete,x));R.append(x)
 assert R
 return dict(raw=path.name,raw_sha256=h.hexdigest(),seed=seed,arm=arm,snapshots=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 R=[run(f)for f in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:
  for x in r["snapshots"]:print(r["seed"],r["arm"],x["phase"],"gain",x["gain"],"sets",x["balanced_sets"],"gap",None if x["exhaustive_utility"]is None else x["exhaustive_utility"]-x["refined_utility"],"steps",len(x["exchanges"]),x["initial_metrics"],x["refined_metrics"],flush=True)
if __name__=="__main__":main()
