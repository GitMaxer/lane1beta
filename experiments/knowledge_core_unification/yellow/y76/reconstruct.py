"""Fixed actual training feature score trajectory; FP64 rank-one diagnostic.
No actual current W claim without capture; calibration on actual Y54 full W.
"""
import argparse,base64,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(r):
 b=base64.b64decode(r["b64"],validate=True);assert sha(b)==r["sha256"]
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).copy()
def margins(S,y):
 a=S.copy();v=a[np.arange(len(y)),y].copy();a[np.arange(len(y)),y]=-np.inf
 return v-a.max(1)
def evaluate(hist,E,Z,G):
 K=sorted(hist);X=np.stack([hist[k]["x"]for k in K]);y=np.array([hist[k]["target"]for k in K])
 start=np.array([hist[k]["i"]for k in K]);C=(X@np.stack(Z).T)*np.array(G)
 C[np.arange(len(E))[None,:]<start[:,None]]=0.
 S0=np.stack([hist[k]["scores"]for k in K]).astype(np.float64);S=S0.copy();E=np.stack(E)
 for lo in range(0,50257,4096):S[:,lo:lo+4096]+=C@E[:,lo:lo+4096].astype(np.float64)
 own=S0+np.array([C[i,j]for i,j in enumerate(start)])[:,None]*E[start].astype(np.float64)
 return K,X,y,S,margins(S0,y),margins(own,y),margins(S,y)
def run(path,calibration=False):
 H=hashlib.sha256();hist={};E=[];Z=[];G=[];rows={};P={};phaseout=[];pending=None;prev_w=None;last=None;t=None;W=None;end=0;chain_count=0;eventless=0;capture=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":last=d
  elif st=="margin_guard":
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");assert last["source"]==sid and last["pos"]==pos and last["eventful"]
   raw=base64.b64decode(last["score_f32_b64"],validate=True);assert sha(raw)==last["score_f32_sha256"] and len(raw)==50257*4
   S=np.frombuffer(raw,np.float32).copy();e=-torch.softmax(torch.tensor(S),dim=0);e[d["target"]]+=1.;assert sha(e.numpy().tobytes())==d["native_error_sha"]
   assert pending is None
   pending=d;E.append(e.numpy().copy());Z.append(decode(d["projected"]).astype(np.float64));G.append(d["gain"])
   if pos==0:hist[sid]=dict(x=decode(d["feature"]).astype(np.float64),target=d["target"],scores=S,i=len(E)-1)
  elif st=="writer":
   r=d["receipt"];assert prev_w is None or prev_w==r["w_before"];prev_w=r["w_after"];chain_count+=1
   if r["scored"]:
    assert pending is not None and pending["lesson_id"]==r["lesson_id"]and pending["role"]==r["role"]and pending["teacher_w_before"]==r["w_before"];pending=None
   else:assert pending is None and r["w_before"]==r["w_after"];eventless+=1
  elif st=="relation_ca3_write":
   sid=d["source"];assert sid not in rows or rows[sid]==d["row"];rows[sid]=d["row"]
  elif st=="panel" and d["tag"].startswith("phase-"):
   ph=int(d["tag"].split("-")[1]);r=d["ranks"][0];row=[q["row"]for q in d["scoped"]if q["stage"]=="relation_selected"and q["authority"]];assert len(row)==1
   sid=[k for k,v in rows.items()if v==row[0]];assert len(sid)==1
   P[ph,d["key"]]=dict(key=d["key"],source=sid[0],exact=d["exact"],native_margin=r["margin"],native_winner=r["winner"],target=r["target"])
  elif st=="phase_result" and not calibration:
   ph=d["phase"];K,X,y,S,m0,m1,m2=evaluate(hist,E,Z,G);idx={k:i for i,k in enumerate(K)}
   R=[]
   for (q,k),r in P.items():
    if q!=ph:continue
    if r["source"]not in idx:R.append(dict(**r,status="UNOBSERVED"));continue
    i=idx[r["source"]];assert y[i]==r["target"];R.append(dict(**r,status="DIAGNOSTIC",original_before=float(m0[i]),own_after=float(m1[i]),frozen_current=float(m2[i]),frozen_winner=int(S[i].argmax()),update_count=len(E)-hist[r["source"]]["i"]))
   assert len(R)==18*ph and sum(x["exact"]for x in R)==d["exact"];phaseout.append(dict(phase=ph,updates=len(E),rows=R));del S
  elif st=="risk_snapshot"and calibration:
   capture=d;K,X,y,calS,m0,m1,m2=evaluate(hist,E,Z,G);W=np.empty((516,50257),np.float32)
  elif st=="full_projector_chunk"and calibration:
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=decode(d["weight"]);end=d["right"]
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE" and pending is None and chain_count==len(E)+eventless
 if calibration:
  assert end==50257 and data_sha256(torch.from_numpy(W))==capture["projector_sha"]
  native=np.empty_like(calS)
  for lo in range(0,50257,4096):native[:,lo:lo+4096]=X@W[:,lo:lo+4096].astype(np.float64)
  delta=np.abs(native-calS);m_delta=np.abs(margins(native,y)-m2)
  return dict(raw_sha256=H.hexdigest(),seed=t["seed"],arm=t["arm"],calibration=True,source_count=len(K),all_actual_score_comparisons=int(delta.size),max_score_delta=float(delta.max()),max_margin_delta=float(m_delta.max()),same_winner=int((native.argmax(1)==calS.argmax(1)).sum()),execution_permitted=False)
 assert len(phaseout)==4 and len(P)==180 and chain_count==432
 return dict(raw_sha256=H.hexdigest(),seed=t["seed"],arm=t["arm"],native_writer_positions=chain_count,eventless=eventless,actual_updates=len(E),phases=phaseout,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--calibration",action="store_true");p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x,a.calibration)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:
  if a.calibration:print(r);continue
  for ph in r["phases"]:
   q=[v for v in ph["rows"]if not v["exact"]and v["status"]=="DIAGNOSTIC"]
   c=Counter("never_positive_after_own"if x["own_after"]<-.001 else "frozen_forgetting"if x["own_after"]>.001 and x["frozen_current"]<-.001 else "frozen_correct_live_wrong"if x["frozen_current"]>.001 else "borderline"for x in q)
   print(r["arm"],ph["phase"],len(q),dict(c))
if __name__=="__main__":main()
