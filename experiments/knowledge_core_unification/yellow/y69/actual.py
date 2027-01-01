"""Actual common-time native full-W audit, not historical synthetic baseline."""
import argparse,base64,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from rectangular import RectInput,choose as full_choose
from selector import choose
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(r):
 b=base64.b64decode(r["b64"],validate=True);assert sha(b)==r["sha256"]
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"])
def run(path):
 H=hashlib.sha256();hist={};last=None;snap=None;full=None;short=None;chunks=[];W=np.empty((516,50257),np.float32);end=0
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":last=d
  elif st=="margin_guard"and snap is None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]!="ONSET");assert last["source"]==sid and last["pos"]==pos and last["eventful"]
   raw=base64.b64decode(last["score_f32_b64"],validate=True);assert sha(raw)==last["score_f32_sha256"]
   scores=np.frombuffer(raw,np.float32).copy();e=-torch.softmax(torch.tensor(scores),dim=0);e[d["target"]]+=1.;assert sha(e.numpy().tobytes())==d["native_error_sha"]
   rec=sha((d["lesson_id"]+d["role"]+d["feature"]["sha256"]+d["projected"]["sha256"]+d["native_error_sha"]+last["score_f32_sha256"]).encode())
   hist.setdefault(sid,{})[pos]=(decode(d["feature"]).astype(np.float64),decode(d["projected"]).astype(np.float64),e.numpy().astype(np.float64),d["gain"],d["target"],rec)
  elif st=="risk_snapshot":snap=d
  elif st=="benefit_snapshot":short=d["proposal"]
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=decode(d["weight"]);end=d["right"];chunks.append(d["weight"]["sha256"])
  elif st=="full_benefit_snapshot":full=d["proposal"]
  elif st=="terminal":terminal=d
 assert terminal["status"]=="COMPLETE" and end==50257 and len(chunks)==13 and full and short and snap
 assert data_sha256(torch.from_numpy(W))==snap["projector_sha"]
 K=tuple(sorted(hist));assert set(K)==set(snap["risk"])and len(K)==36 and all(set(v)=={0,1}for v in hist.values())
 X=np.stack([hist[s][0][0]for s in K])
 ctx=tuple(int(s.split("-")[1])for s in K);cand=tuple(s for s,c in zip(K,ctx)if c<2);y=np.array([hist[s][0][4]for s in K],np.int64)
 C=np.array([[X@hist[s][p][1]for p in(0,1)]for s in cand]);G=np.array([[hist[s][p][3]for p in(0,1)]for s in cand]);E=np.array([[hist[s][p][2]for p in(0,1)]for s in cand]);P=np.array([[hist[s][p][4]for p in(0,1)]for s in cand],np.int64)
 known=tuple(sorted(set(map(int,y))|set(map(int,P.flat))));calls=0
 def fallback():
  nonlocal calls
  calls+=1
  S=np.empty((len(K),50257),np.float64)
  for lo in range(0,50257,4096):S[:,lo:lo+4096]=X@W[:,lo:lo+4096].astype(np.float64)
  q=RectInput(K,cand,tuple(range(50257)),y,S,C,G,E,P,ctx,known,(),tuple(hist[s][0][5]for s in K),tuple(sha((hist[s][0][5]+hist[s][1][5]).encode())for s in cand),"current_full_training_claim",snap["projector_sha"])
  return full_choose(q,prior=(0,1),quota=6,method="bounded",top_k=32)
 t=time.perf_counter();r=choose(W,X,y,C,G,E,K,cand,ctx,(0,1),6,known,fallback);fast_s=time.perf_counter()-t
 fast_calls=calls;t=time.perf_counter();exact=fallback();exact_s=time.perf_counter()-t
 assert r["result"]["chosen"]==exact["chosen"]==full["chosen"]
 delta=float(np.max(np.abs(np.asarray(r["result"]["after"])-exact["after"])))
 obj_delta=abs(r["result"]["objective"]-exact["objective"])
 assert delta<1e-10 and obj_delta<1e-10
 return dict(raw=path.name,raw_sha256=H.hexdigest(),seed=terminal["seed"],arm=terminal["arm"],current_W_verified_sha=snap["projector_sha"],actual_chunk_sha=chunks,fast=r,fast_seconds=fast_s,exact_seconds=exact_s,fast_fallback_calls=fast_calls,max_margin_delta=delta,objective_delta=obj_delta,execution_permitted=False)

def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:print(r["arm"],r["fast"]["mode"],r["fast_fallback_calls"],r["max_margin_delta"],r["objective_delta"],r["fast_seconds"],r["exact_seconds"],flush=True)
if __name__=="__main__":main()
