"""Exact native W chain diagnostic: training-anchor versus current source probe.
No inference edits, no held labels, prefix only (phase2 & phase3 probes).
"""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def decode(r):
 b=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==r["sha256"]
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).copy()
def margins(S,y):
 a=S.copy();v=a[np.arange(len(y)),y].copy();a[np.arange(len(y)),y]=-np.inf
 return v-a.max(1)
def diag(W,ph,probes,hist,pr,panels,chain):
 K=sorted(probes);assert len(K)==18*(ph-1)
 X=np.stack([hist[k]["x"]for k in K]).astype(np.float64);Y=np.stack([decode(probes[k]["feature"])for k in K]).astype(np.float64);targets=np.array([probes[k]["target"]for k in K])
 assert all(hist[k]["target"]==targets[i]for i,k in enumerate(K))
 S=np.empty((len(K),50257),np.float64);F=np.empty_like(S)
 for lo in range(0,50257,4096):
  M=W[:,lo:lo+4096].double().numpy();S[:,lo:lo+4096]=X@M;F[:,lo:lo+4096]=Y@M
 m=margins(S,targets);f=margins(F,targets);out=[];wsha=data_sha256(W);maxerr=0.
 for i,k in enumerate(K):
  p=probes[k];r=pr[k];a=panels[k];assert p["feature"]["sha256"]==sha(Y[i].astype(np.float32));fresh=p["kind"]=="actual_current_training_probe"
  if fresh:
   assert r["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"and r["authority"] and r["projector_sha"]==wsha and r["feature"]["sha256"]==p["feature"]["sha256"]and a["ranks"][0]["score_f32_sha256"]==r["score_sha"] and a["ranks"][0]["eventful"]
   raw=base64.b64decode(a["ranks"][0]["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==r["score_sha"]
   score=np.frombuffer(raw,np.float32);delta=float(np.max(np.abs(score-F[i])));assert delta<3e-5;maxerr=max(maxerr,delta)
  else:assert p["kind"]=="historical_scored_ONSET"and r["status"]=="UNAVAILABLE_ACTUAL_ONSET"and np.array_equal(X[i],Y[i])
  norm=float(np.linalg.norm(X[i])*np.linalg.norm(Y[i]));cos=float(X[i]@Y[i]/norm)if norm>0 else None
  out.append(dict(source=k,source_row=p["row"],target=int(targets[i]),kind=p["kind"],historical_feature_sha=hist[k]["sha"],current_feature_sha=p["feature"]["sha256"],historical_margin=float(m[i]),current_margin=float(f[i]),cosine=cos,read_delta=float(np.linalg.norm(X[i,:384]-Y[i,:384])),population_delta=float(np.linalg.norm(X[i,384:512]-Y[i,384:512])),aux_delta=float(np.linalg.norm(X[i,512:]-Y[i,512:])),actual_eventful_current=fresh))
 actual=[x for x in out if x["actual_eventful_current"]]
 return dict(phase=ph,chain_updates=chain,actual_W_sha=wsha,actual_current_probes=len(actual),actual_historical_fallback=len(out)-len(actual),actual_full_score_max_error=maxerr,positive_hist=sum(v["historical_margin"]>0 for v in actual),positive_current=sum(v["current_margin"]>0 for v in actual),hist_pos_cur_neg=sum(v["historical_margin"]>.001 and v["current_margin"]<-.001 for v in actual),hist_neg_cur_pos=sum(v["historical_margin"]<-.001 and v["current_margin"]>.001 for v in actual),both_positive=sum(v["historical_margin"]>.001 and v["current_margin"]>.001 for v in actual),abs_margin_change_max=max(abs(v["current_margin"]-v["historical_margin"])for v in actual),cosine_min=min(v["cosine"]for v in actual),rows=out,execution_permitted=False)
def run(path,stop=3):
 H=hashlib.sha256();W=None;end=0;anchor=None;hist={};last=None;probes={};pr={};panels={};chain=0;pending=None;out=[];arm=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="start":arm=d["arm"]
  elif st=="relation_token_result":last=d
  elif st=="margin_guard":
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");ph=(int(d["lesson_id"].split("-")[0][4:])-1)//3+1
   if pos==0:hist[sid]=dict(x=decode(d["feature"]),target=d["target"],sha=d["feature"]["sha256"])
   if ph==1:continue
   assert W is not None and end==50257 and pending is None and last["source"]==sid and last["pos"]==pos and last["eventful"]
   raw=base64.b64decode(last["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==last["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   before=sha(W.numpy());assert before==d["teacher_w_before"]
   z=torch.from_numpy(decode(d["projected"]));tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=d["gain"])
   pending=(d["lesson_id"],d["role"],before,sha(W.numpy()));chain+=1
  elif st=="writer" and W is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W.numpy())
  elif st=="panel" and d["tag"].startswith("training_probe-"):
   ph=int(d["tag"].split("-")[1]);panels.setdefault(ph,{})[d["key"]]=d
  elif st=="probe_recovery":pr.setdefault(d["phase"],{})[d["source"]]=d
  elif st=="all_rival_probe":
   ph=d["phase"];probes.setdefault(ph,{})[d["source"]]=d
   if ph>=3 and len(probes[ph])==18*(ph-1):
    assert pending is None;out.append(diag(W,ph,probes[ph],hist,pr[ph],panels[ph],chain))
    if ph==stop:break
  elif st=="projector_chain_anchor":
   assert W is None;anchor=d;W=torch.empty(d["shape"],dtype=torch.float32)
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(decode(d["weight"]));end=d["right"]
   if end==50257:
    assert sha(W.numpy())==anchor["weight_sha"] and data_sha256(W)==anchor["logical_sha"];out.append(diag(W,2,probes[2],hist,pr[2],panels[2],chain))
    if stop==2:break
 assert len(out)==stop-1
 return dict(status="EXACT_SOURCE_REFRESH_PREFIX_ONLY",arm=arm,raw_prefix_sha256=H.hexdigest(),phases=out,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--stop",type=int,default=3);a=p.parse_args();torch.set_num_threads(1);R=[run(x,a.stop)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:
  for ph in r["phases"]:print(r["arm"],{k:v for k,v in ph.items()if k!="rows"},flush=True)
if __name__=="__main__":main()
