"""Actual Y72 current phase3 W and source-only probes, detached local updates."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import _update_projector
from slab import intervals,margins
from align_dual import choose
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dec(r):
 b=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==r["sha256"]
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).copy()
def score(W,Q):
 S=np.empty((len(Q),50257),np.float64)
 for lo in range(0,50257,4096):S[:,lo:lo+4096]=Q@W[:,lo:lo+4096].double().numpy()
 return S
def load(path):
 H=hashlib.sha256();W=None;end=0;hist={};last=None;probes={};pr={};pending=None;anchor=None;arm=None;chain=0
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="start":arm=d["arm"]
  elif st=="relation_token_result":last=d
  elif st=="margin_guard":
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");ph=(int(d["lesson_id"].split("-")[0][4:])-1)//3+1
   assert last["source"]==sid and last["pos"]==pos and last["eventful"]
   raw=base64.b64decode(last["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==last["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   if pos==0:hist[sid]=dict(x=dec(d["feature"]),e=e.numpy().copy(),g=d["gain"],target=d["target"])
   if ph==1:continue
   assert W is not None and end==50257 and pending is None
   before=sha(W.numpy());assert before==d["teacher_w_before"]
   z=torch.from_numpy(dec(d["projected"]));tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=d["gain"])
   pending=(d["lesson_id"],d["role"],before,sha(W.numpy()));chain+=1
  elif st=="writer"and W is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W.numpy())
  elif st=="projector_chain_anchor":
   anchor=d;W=torch.empty(d["shape"],dtype=torch.float32)
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
   if end==50257:assert sha(W.numpy())==anchor["weight_sha"] and data_sha256(W)==anchor["logical_sha"]
  elif st=="probe_recovery"and d["phase"]==3:pr[d["source"]]=d
  elif st=="all_rival_probe"and d["phase"]==3:
   assert d["kind"]=="actual_current_training_probe"and pr[d["source"]]["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"and pr[d["source"]]["authority"]
   probes[d["source"]]=d
   if len(probes)==36:
    assert pending is None;break
 assert end==50257 and len(probes)==36 and set(probes)==set(hist)
 wsha=data_sha256(W);assert all(r["projector_sha"]==wsha and r["feature"]["sha256"]==probes[k]["feature"]["sha256"]for k,r in pr.items())
 return H.hexdigest(),W,probes,hist,arm,chain,wsha
def run(path):
 h,W,probes,hist,arm,chain,wsha=load(path);K=sorted(probes);Q=np.stack([dec(probes[k]["feature"])for k in K]).astype(np.float64);y=np.array([probes[k]["target"]for k in K]);S=score(W,Q);m=margins(S,y);R=[]
 for j,k in enumerate(K):
  if int(k.split("-")[1])<2:continue
  old=np.flatnonzero(np.arange(len(K))!=j);x=hist[k]["x"].astype(np.float64);q=Q[j];e=hist[k]["e"].astype(np.float64);g=hist[k]["g"];t=hist[k]["target"];assert t==y[j]
  l,u,base,f=intervals(S[old],y[old],e,g);z,b,meta=choose(x,q,Q[old],l,u)
  T=score(W,x[None,:]);tm=float(margins(T,np.array([t]))[0]);cases={}
  for name,v in (("native",x),("teacher_trust",b),("read_aligned",z)):
   pred=margins(S+g*np.outer(Q@v,e),y)
   W2=W.clone();_update_projector(W2,torch.from_numpy(v.astype(np.float32)),torch.from_numpy(e.astype(np.float32)),g,optimizer="sgd",weight_decay=0.)
   a=margins(score(W2,Q),y);ta=float(margins(score(W2,x[None,:]),np.array([t]))[0]);del W2
   delta=float(np.max(np.abs(a-pred)));assert delta<3e-5
   losses=int(np.sum((base>0)&(a[old]<f-3e-5)));cross=int(np.sum((base>0)&(a[old]<=0)))
   if name!="native":assert losses==0
   cases[name]=dict(other_floor_losses=losses,other_margin_crossings=cross,positive_other=int((base>0).sum()),current_read_margin_gain=float(a[j]-m[j]),historical_teacher_margin_gain=ta-tm,actual_rounding_delta=delta)
  R.append(dict(source=k,current_target=t,actual_probe_sha=probes[k]["feature"]["sha256"],solver=meta,cases=cases))
 return dict(status="EXACT_CURRENT_W_CLONE_FORECAST",raw_prefix_sha256=h,arm=arm,source_count=len(K),protected_current_positive=int((m>0).sum()),native_chain_updates=chain,actual_W_sha=wsha,candidates=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 R=r["candidates"];print({k:{m:sum(x["cases"][k][m]for x in R)for m in ("other_floor_losses","other_margin_crossings","current_read_margin_gain","historical_teacher_margin_gain")}for k in ("native","teacher_trust","read_aligned")})
if __name__=="__main__":main()
