"""Actual common-time native full-W audit, not historical synthetic baseline."""
import argparse,base64,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from slab import intervals,project,margins
from trust import acquire
from dual_trust import choose as certified
from ziwago.cortex.spiking_language import _update_projector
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
 X=np.stack([hist[s][0][0]for s in K]);y=np.array([hist[s][0][4]for s in K]);ctx=np.array([int(s.split("-")[1])for s in K])
 def scores(A):
  S=np.empty((len(K),50257),np.float64)
  for lo in range(0,50257,4096):S[:,lo:lo+4096]=X@A[:,lo:lo+4096].astype(np.float64)
  return S
 S=scores(W);old=np.flatnonzero(ctx<2);native=margins(S,y);positive=native[old]>0;R=[]
 for j in np.flatnonzero(ctx>=2):
  sid=K[j];x,_,e,g,t,receipt=hist[sid][0]
  l,h,m,f=intervals(S[old],y[old],e,g)
  z,ray,meta=project(x,X[old],l,h);trust,tm=acquire(x,X[old],l,h);cert,cm=certified(x,X[old],l,h);dose=x*(np.linalg.norm(trust)/np.linalg.norm(x))
  cases={}
  for name,xx in (("stock",x),("slab",z),("ray",ray),("trust",trust),("certified",cert),("dose_norm",dose)):
   predicted=margins(S+g*np.outer(X@xx,e),y)
   W2=torch.from_numpy(W.copy());_update_projector(W2,torch.from_numpy(xx.astype(np.float32)),torch.from_numpy(e.astype(np.float32)),g,optimizer="sgd",weight_decay=0.)
   A=scores(W2.numpy());actual=margins(A,y);del W2,A
   delta=float(np.max(np.abs(actual-predicted)));assert delta<3e-5
   violated=int(np.sum((actual[old]<f-3e-5)&positive));cross=int(np.sum((actual[old]<=0)&positive))
   if name in ("slab","ray","trust","certified"):assert violated==0
   cases[name]=dict(old_floor_losses=violated,old_margin_crossings=cross,positive_old=int(positive.sum()),own_margin_gain=float(actual[j]-native[j]),credit_ratio=float(np.linalg.norm(xx)/np.linalg.norm(x)),predicted_actual_max_error=delta,min_floor_clearance=float(np.min((actual[old]-f)[positive])) if positive.any() else None)
  R.append(dict(source=sid,actual_historical_error_receipt=receipt,solver=meta,trust_solver=tm,certified_solver=cm,cases=cases))
 return dict(raw=path.name,raw_sha256=H.hexdigest(),current_W_verified_sha=snap["projector_sha"],actual_chunk_sha=chunks,seed=terminal["seed"],arm=terminal["arm"],old_probe_count=len(old),positive_old_count=int(positive.sum()),candidate_count=len(R),candidates=R,execution_permitted=False)

def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:print(r["arm"],r["positive_old_count"],r["candidate_count"],{m: {k:sum(x["cases"][m][k]for x in r["candidates"])for k in ("old_floor_losses","old_margin_crossings","own_margin_gain")} for m in ("stock","slab","ray","trust","certified","dose_norm")},flush=True)
if __name__=="__main__":main()
