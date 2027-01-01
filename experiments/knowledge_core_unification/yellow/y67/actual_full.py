"""Actual common-time native full-W audit, not historical synthetic baseline."""
import argparse,base64,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from rectangular import RectInput,choose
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
 ctx=tuple(int(s.split("-")[1])for s in K);cand=tuple(s for s,c in zip(K,ctx)if c<2);y=np.array([hist[s][0][4]for s in K],np.int64)
 C=np.array([[X@hist[s][p][1]for p in(0,1)]for s in cand]);G=np.array([[hist[s][p][3]for p in(0,1)]for s in cand]);E=np.array([[hist[s][p][2]for p in(0,1)]for s in cand]);P=np.array([[hist[s][p][4]for p in(0,1)]for s in cand],np.int64)
 known=tuple(sorted(set(map(int,y))|set(map(int,P.flat))));I=np.arange(len(K))
 # Raw current W + actual risk receipt is caller's native data proof,
 # not independent fact authority or execution permit.
 q=RectInput(K,cand,tuple(range(50257)),y,S,C,G,E,P,ctx,known,(),tuple(hist[s][0][5]for s in K),tuple(sha((hist[s][0][5]+hist[s][1][5]).encode())for s in cand),"current_full_training_claim",snap["projector_sha"])
 T={};R={}
 for method in ("bounded","dense","shortlist"):
  t=time.perf_counter();R[method]=choose(q,prior=(0,1),quota=6,method=method,top_k=32);T[method]=time.perf_counter()-t
 for k in ("chosen","receipts","before","after","objective"):assert R["bounded"][k]==R["dense"][k]
 assert R["bounded"]["chosen"]==full["chosen"] and R["shortlist"]["chosen"]==short["chosen"]
 assert np.max(np.abs(np.asarray(R["bounded"]["after"])-full["after"]))<1e-10
 unknown=np.setdiff1d(np.arange(50257),known);selected=[];all_checks=0;outside_higher=0;min_gap=np.inf;stage=[]
 def census(A):
  v=A[:,known].copy();v[I,np.searchsorted(known,y)]=-np.inf;nearest=v.max(axis=1);other=A[:,unknown].max(axis=1);gap=nearest-other
  return int((gap<0).sum()),float(gap.min())
 for _ in range(6):
  for c in(0,1):
   pool=[i for i,s in enumerate(cand)if int(s.split("-")[1])==c and i not in selected]
   for j in pool:
    D=G[j,0]*(C[j,0,:,None]*E[j,0,None,:])+G[j,1]*(C[j,1,:,None]*E[j,1,None,:])
    count,gap=census(S+D);all_checks+=len(K);outside_higher+=count;min_gap=min(min_gap,gap)
   j=cand.index(R["dense"]["chosen"][len(selected)]);selected.append(j);S+=G[j,0]*(C[j,0,:,None]*E[j,0,None,:])+G[j,1]*(C[j,1,:,None]*E[j,1,None,:]);stage.append(census(S))
 return dict(raw=path.name,raw_sha256=H.hexdigest(),seed=terminal["seed"],arm=terminal["arm"],current_W_verified_sha=snap["projector_sha"],actual_chunk_sha=chunks,methods=R,timing_s=T,exact_full_vs_original_order=True,exact_shortlist_vs_original_order=True,full_candidate_probe_checks=all_checks,omitted_rival_higher=outside_higher,min_known_rival_clearance=min_gap,stage_rival_census=stage,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:print(r["arm"],r["full_candidate_probe_checks"],r["omitted_rival_higher"],r["min_known_rival_clearance"],r["timing_s"],flush=True)
if __name__=="__main__":main()
