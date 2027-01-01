"""Diagnostic source-anchor geometry; no inference use or native fitting."""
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
def normalized(X):
 return X/np.maximum(np.linalg.norm(X,axis=-1,keepdims=True),1e-30)
# No held labels used in the coordinates. Baseline context appears in already
# qualified query and source record; only training anchors estimate mean.
def scores(x,X,context,contexts,mode):
 if mode=="full":return normalized(X)@normalized(x)
 if mode=="read":return normalized(X[:,:384])@normalized(x[:384])
 if mode=="population":return normalized(X[:,384:512])@normalized(x[384:512])
 if mode=="global_center":
  mu=X.mean(0);return normalized(X-mu)@normalized(x-mu)
 if mode=="context_center":
  M=np.stack([X[contexts==c].mean(0)for c in contexts]);mu=X[contexts==context].mean(0);return normalized(X-M)@normalized(x-mu)
 if mode=="block_balanced":
  return .5*(normalized(X[:,:384])@normalized(x[:384]))+.5*(normalized(X[:,384:512])@normalized(x[384:512]))
 raise ValueError(mode)
MODES=("full","read","population","global_center","context_center","block_balanced")
def outcome(v,rows,y,r,target):
 # All ties count as ambiguous: never optimistic tie-breaking.
 i=np.flatnonzero(rows==r);assert len(i)==1;i=int(i[0]);maxv=float(v.max());top=np.flatnonzero(v>=maxv-1e-12);own=float(v[i]);same=y==target
 return dict(own_cos=own,rank_min=1+int((v>own+1e-12).sum()),rank_max=int((v>=own-1e-12).sum()),source_unique=bool(len(top)==1 and rows[top[0]]==r),target_unique=bool(np.all(y[top]==target)and len(top)>0),target_gap=float(v[same].max()-v[~same].max()) if same.any()and (~same).any()else None)
def run(path):
 H=hashlib.sha256();hist={};rowmap={};features={};P=[];cases=None;T=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="start":cases={c["key"]:c for c in d["cases"]}
  elif st=="margin_guard"and d["role"]=="ONSET":
   k=d["lesson_id"].split("-",2)[2];assert k.startswith("train-");hist[k]=(decode(d["feature"]).astype(np.float64),d["target"],d["feature"]["sha256"])
  elif st=="relation_ca3_write":
   k=d["source"];assert k not in rowmap or rowmap[k]==d["row"];rowmap[k]=d["row"]
  elif st=="population_gain"and not d["training"]and d["kind"]=="feature"and d["source"]:
   v=decode(d["after"]);features[d["source"],data_sha256(torch.from_numpy(v))]=v.astype(np.float64)
  elif st=="panel"and d["tag"].startswith("phase-"):
   k=d["key"];ph=int(d["tag"].split("-")[1]);r=d["ranks"][0];assert r["eventful"] and r["position"]==0
   rows=[a["row"]for a in d["scoped"]if a["stage"]=="relation_selected"and a["authority"]];assert len(rows)==1
   target=cases[k]["response_ids"][0];assert target==r["target"];source=[k0 for k0,row in rowmap.items()if row==rows[0]];assert len(source)==1
   sid=source[0]
   if sid not in hist:
    P.append(dict(phase=ph,key=k,source=sid,exact=d["exact"],status="NO_ACTUAL_HISTORICAL_ONSET"));continue
   ids=sorted(hist);assert set(ids)<=set(rowmap);x=features[k,r["feature_sha256"]];X=np.stack([hist[z][0]for z in ids]);y=np.array([hist[z][1]for z in ids]);ctx=np.array([int(z.split("-")[1])for z in ids]);c=int(k.split("-")[1]);rs=np.array([rowmap[z]for z in ids]);assert hist[sid][1]==target
   R={}
   for mode in MODES:
    v=scores(x,X,c,ctx,mode);R[mode]=outcome(v,rs,y,rows[0],target)
    m=ctx==c;R[mode+"_same_context"]=outcome(v[m],rs[m],y[m],rows[0],target)
   P.append(dict(phase=ph,key=k,source=sid,source_row=rows[0],exact=d["exact"],target=target,native_winner=r["winner"],native_margin=r["margin"],anchor_count=len(ids),historical_feature_sha=hist[sid][2],current_feature_sha=r["feature_sha256"],status="ACTUAL_SOURCE_ANCHOR",modes=R))
  elif st=="terminal":T=d
 assert T["status"]=="COMPLETE" and len(P)==180 and all(sum(x["exact"]for x in P if x["phase"]==i)==T["phases"][i-1]["exact"]for i in range(1,5))
 summaries=[]
 for ph in range(1,5):
  for group in ("all","correct","incorrect"):
   Q=[v for v in P if v["phase"]==ph and v["status"]=="ACTUAL_SOURCE_ANCHOR" and (group=="all" or v["exact"]==(group=="correct"))]
   R={}
   for mode in [m for m in MODES]+[m+"_same_context"for m in MODES]:
    A=[v["modes"][mode]for v in Q];R[mode]=dict(source_unique=sum(x["source_unique"]for x in A),target_unique=sum(x["target_unique"]for x in A),mean_source_cos=float(np.mean([x["own_cos"]for x in A]))if A else None,median_rank=float(np.median([x["rank_max"]for x in A]))if A else None)
   summaries.append(dict(phase=ph,group=group,count=len(Q),modes=R))
 return dict(raw_sha256=H.hexdigest(),seed=T["seed"],arm=T["arm"],panels=P,summaries=summaries,missing_historical_ONSET=sum(v["status"]!="ACTUAL_SOURCE_ANCHOR"for v in P),execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:
  for q in r["summaries"]:
   if q["phase"]==4:print(r["arm"],q["group"],q["count"],{k:(v["source_unique"],v["target_unique"],v["median_rank"])for k,v in q["modes"].items()})
if __name__=="__main__":main()
