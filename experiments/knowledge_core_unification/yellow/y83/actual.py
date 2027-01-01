"""Actual common-time native full-W audit, not historical synthetic baseline."""
import argparse,base64,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from dose_dp import forecast,allocate
from allocation import margins,utility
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
 X=np.stack([hist[s][0][0]for s in K]);S=np.empty((len(K),50257),np.float64)
 for lo in range(0,50257,4096):S[:,lo:lo+4096]=X@W[:,lo:lo+4096].astype(np.float64)
 del W
 ctx=np.array([int(s.split("-")[1])for s in K]);cand=tuple(s for s,c in zip(K,ctx)if c>=2);y=np.array([hist[s][0][4]for s in K],np.int64)
 C=np.array([[(X@hist[s][pos][1])*hist[s][pos][3]for pos in (0,1)]for s in cand]).transpose(0,2,1)
 E=np.array([[hist[s][pos][2]for pos in (0,1)]for s in cand])
 forecasts={s:forecast(S[K.index(s)],int(y[K.index(s)]),float(X[K.index(s)]@X[K.index(s)]),hist[s][0][3])for s in cand}
 plans={str(c):allocate({s:forecasts[s]for s in cand if int(s.split("-")[1])==c})for c in (2,3)}
 counts={s:v for p in plans.values()for s,v in p["counts"].items()}
 baseline_counts={s:1 for s in cand};new=ctx>=2;old=~new;base=margins(S,y)
 def eval_counts(cnt):
  order=[]
  for c in (2,3):
   a=[s for s in cand if int(s.split("-")[1])==c]
   seq=[s for i in range(2)for s in a if cnt[s]>i];assert len(seq)==9;order.append(seq)
  order=[s for pair in zip(*order)for s in pair];B=S.copy()
  for s in order:j=cand.index(s);B+=C[j]@E[j]
  m=margins(B,y)
  return dict(order=order,expected_own_crossings=sum(forecasts[s][0]<.05 and forecasts[s][cnt[s]]>=.05 for s in cand),utility_gain=utility(m,base,new)-utility(base,base,new),new_positive=int(np.sum((m>0)&new)),old_positive=int(np.sum((m>0)&old)),old_floor_drops=int(np.sum((base>0)&old&(m<np.minimum(base,.05)-1e-8))))
 return dict(raw=path.name,raw_sha256=H.hexdigest(),current_W_verified_sha=snap["projector_sha"],actual_chunk_sha=chunks,seed=terminal["seed"],arm=terminal["arm"],forecasts=forecasts,plans=plans,baseline=eval_counts(baseline_counts),allocated=eval_counts(counts),execution_permitted=False)

def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:print(r["arm"],r["baseline"],r["allocated"],flush=True)
if __name__=="__main__":main()
