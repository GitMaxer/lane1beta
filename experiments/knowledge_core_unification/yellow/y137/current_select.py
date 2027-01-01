"""Actual source-only full vocabulary selection comparison, not live learning."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y102"),str(ROOT/"y53"),str(ROOT/"y128")]
from diagnose import dec,score
from bounded_utility import choose,margins,utility
from selected_archive import selected
def req(v,m):
 if not v:raise ValueError(m)
def want(d):
 return d["stage"]in("full_projector_chunk","risk_snapshot","relation_token_result","margin_guard","all_rival_probe","full_benefit_snapshot","selection","terminal")
def run(path,proof,receipt=None,panel_capture=None):
 H=hashlib.sha256();W=torch.empty((516,50257),dtype=torch.float32);end=0;last=None;hist={};P={};frozen=None;proposal=None;selection=None;t=None;raw_sha=None
 def lines():
  for l in path.open("rb"):H.update(l);yield json.loads(l)
 if receipt:raw_sha=json.loads(receipt.read_text())["raw_sha256"]
 for d in (lines()if receipt is None else selected(path,receipt,want)):
  st=d["stage"]
  if st=="relation_token_result":last=d
  elif st=="margin_guard":
   w=int(d["lesson_id"].split("-")[0][4:]);sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP")
   if w<=6:
    req(last["source"]==sid and last["pos"]==pos and last["eventful"],"observed historical native scored position")
    v=base64.b64decode(last["score_f32_b64"],validate=True);req(hashlib.sha256(v).hexdigest()==last["score_f32_sha256"],"actual native score")
    e=-torch.softmax(torch.tensor(np.frombuffer(v,np.float32).copy()),dim=0);e[d["target"]]+=1.
    req(hashlib.sha256(e.numpy().tobytes()).hexdigest()==d["native_error_sha"],"independent exact native CE")
    hist.setdefault(sid,{})[pos]=(dec(d["feature"]).astype(np.float64),dec(d["projected"]).astype(np.float64),e.numpy().astype(np.float64),d["gain"],d["target"])
  elif st=="risk_snapshot":frozen=d
  elif st=="full_projector_chunk":
   req(d["left"]==end and d["right"]==min(end+4096,50257),"exact original current full W")
   W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="full_benefit_snapshot":proposal=d
  elif st=="selection":selection=d
  elif st=="all_rival_probe":
   req(d["kind"]=="actual_current_training_probe"and d["source"]not in P,"real current source read not historical fallback")
   P[d["source"]]=d
  elif st=="terminal":t=d
 h=raw_sha if receipt else H.hexdigest()
 req(t and t["status"]=="COMPLETE"and h==proof["raw_sha256"]and proof["status"]=="INDEPENDENT_Y108_ACTUAL_SOURCE_PAIR_PARITY_PASS"and end==50257 and frozen and proposal and selection and len(hist)==len(P)==36 and set(hist)==set(P),"complete prior independently qualified actual stream")
 req(proposal["projector_sha"]==frozen["projector_sha"]==data_sha256(W),"current original full W")
 K=sorted(P);req(all(set(hist[k])=={0,1}and hist[k][0][4]==P[k]["target"]for k in K),"all original source-bound positions")
 Q0=np.stack([hist[k][0][0]for k in K]);Q1=np.stack([dec(P[k]["feature"]).astype(np.float64)for k in K]);y=np.array([P[k]["target"]for k in K]);groups=[int(k.split("-")[1])for k in K]
 E=np.array([[hist[k][p][2]for p in (0,1)]for k in K],dtype=np.float64);short=[q["token"]for q in frozen["candidate_columns"]]
 S=[];C=[];pick=[]
 for Q in (Q0,Q1):
  S0=score(W,Q);C0=np.array([[(Q@hist[k][p][1])*hist[k][p][3]for p in (0,1)]for k in K]).transpose(0,2,1)
  r=choose(K,S0,y,C0,E,groups,[0,1],6,short);S.append(S0);C.append(C0);pick.append(r)
 req(pick[0]["chosen"]==proposal["proposal"]["chosen"]==selection["chosen"]and abs(pick[0]["objective"]-proposal["proposal"]["objective"])<1e-8,"exact original actual native historical plan")
 def evaluate(i,chosen):
  a=S[i].copy();b=margins(a,y)
  for k in chosen:
   j=K.index(k);a+=C[i][j,:,0,None]*E[j,0,None,:]+C[i][j,:,1,None]*E[j,1,None,:]
  v=margins(a,y);f=np.clip(b,0.,.05)
  return dict(utility_gain=utility(v,b,4.)-utility(b,b,4.),initial_positive=int((b>0).sum()),final_positive=int((v>0).sum()),floor_losses=int(np.sum((b>0)&(v<f-1e-8))),positive_crossings=int(np.sum((b>0)&(v<=0))),margins_before=b.tolist(),margins_after=v.tolist())
 old=pick[0]["chosen"];new=pick[1]["chosen"];
 if panel_capture is not None:panel_capture(K,S[1],y,C[1],E,groups,short,old,new)
 R=dict(historical_plan_on_historical=evaluate(0,old),current_plan_on_historical=evaluate(0,new),historical_plan_on_current=evaluate(1,old),current_plan_on_current=evaluate(1,new))
 return dict(status="EXACT_CURRENT_SOURCE_REHEARSAL_SELECTION_FORECAST",seed=t["seed"],raw_sha256=h,archived_source=receipt is not None,source_count=36,old_chosen=old,new_chosen=new,overlap=len(set(old)&set(new)),actual_read_cos_mean=float(np.mean(np.sum(Q0*Q1,axis=1)/(np.linalg.norm(Q0,axis=1)*np.linalg.norm(Q1,axis=1)))),plans=pick,evaluation=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("proof",type=Path);p.add_argument("--receipt",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw,json.loads(a.proof.read_text()),a.receipt)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print(r["seed"],r["overlap"],{k:{i:v[i]for i in ("utility_gain","initial_positive","final_positive","floor_losses","positive_crossings")}for k,v in r["evaluation"].items()})
if __name__=="__main__":main()
