"""Actual common time W bounded shortlist experiment; full exact oracle."""
import argparse,base64,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from certificate import bounds,update_bound,certified,stream_bounds
from ziwago.organism.trainer_handoff import data_sha256
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(r):
 b=base64.b64decode(r["b64"],validate=True);assert sha(b)==r["sha256"]
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"])
def run(path):
 H=hashlib.sha256();hist={};last=None;snap=None;full=None;W=np.empty((516,50257),np.float32);end=0
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":last=d
  elif st=="margin_guard"and snap is None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]!="ONSET");assert last["source"]==sid and last["pos"]==pos and last["eventful"]
   raw=base64.b64decode(last["score_f32_b64"],validate=True);assert sha(raw)==last["score_f32_sha256"]
   scores=np.frombuffer(raw,np.float32).copy();e=-torch.softmax(torch.tensor(scores),dim=0);e[d["target"]]+=1.;assert sha(e.numpy().tobytes())==d["native_error_sha"]
   hist.setdefault(sid,{})[pos]=(decode(d["feature"]).astype(np.float64),decode(d["projected"]).astype(np.float64),e.numpy().astype(np.float64),d["gain"],d["target"])
  elif st=="risk_snapshot":snap=d
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=decode(d["weight"]);end=d["right"]
  elif st=="full_benefit_snapshot":full=d["proposal"]
  elif st=="terminal":terminal=d
 assert terminal["status"]=="COMPLETE"and end==50257 and data_sha256(torch.from_numpy(W))==snap["projector_sha"]
 K=tuple(sorted(hist));assert set(K)==set(snap["risk"])and len(K)==36 and all(set(v)=={0,1}for v in hist.values())
 X=np.stack([hist[s][0][0]for s in K]);y=np.array([hist[s][0][4]for s in K]);known=tuple(sorted(set(map(int,y))|{50256}));yl=np.searchsorted(known,y);I=np.arange(len(K))
 t=time.perf_counter();U,O,peak=stream_bounds(W,X,known);B=X@W[:,known].astype(np.float64);build=time.perf_counter()-t
 ref,ii=bounds(W,X,known);bound_delta=float(np.max(np.abs(U-ref)));assert np.array_equal(O,ii)and bound_delta<1e-10
 # Independent actual ground truth, used only in evaluation, not proposed fast path.
 S=np.empty((len(K),50257),np.float64)
 for lo in range(0,50257,4096):S[:,lo:lo+4096]=X@W[:,lo:lo+4096].astype(np.float64)
 del W
 assert np.max(np.abs(B-S[:,known]))<1e-10
 assert np.all(S[:,O].max(axis=1)<=U)
 baseline_cert=int(certified(B,yl,U).sum());base_bound=U.copy();base_scores=S.copy()
 ctx=[int(s.split("-")[1])for s in K];cand=[i for i,c in enumerate(ctx)if c<2]
 C=np.array([[(X@hist[K[j]][p][1])*hist[K[j]][p][3]for p in(0,1)]for j in cand]).transpose(0,2,1)
 E=np.array([[hist[K[j]][p][2]for p in(0,1)]for j in cand]);known_E=E[:,:,known];off_E=E[:,:,O]
 selected=[];certs=0;total=0;fallback=0;maxdelta=0.;lastclear=[]
 for _ in range(6):
  for c in(0,1):
   pool=[j for j,i in enumerate(cand)if ctx[i]==c and j not in selected]
   for j in pool:
    D=C[j,:,0,None]*E[j,0,None,:]+C[j,:,1,None]*E[j,1,None,:];dk=C[j,:,0,None]*known_E[j,0,None,:]+C[j,:,1,None]*known_E[j,1,None,:]
    upper=np.nextafter(U+update_bound(C[j],off_E[j]),np.inf)
    vv=B+dk;mask=certified(vv,yl,upper);V=S+D
    assert np.all(V[:,O].max(axis=1)<=upper)
    a=vv.copy();a[I,yl]=-np.inf;target=vv[I,yl];rr=V.copy();rr[I,y]=-np.inf;native=V[I,y]-rr.max(axis=1)
    if mask.any():
     diff=float(np.max(np.abs((target-a.max(axis=1))[mask]-native[mask])));assert diff<1e-10;maxdelta=max(maxdelta,diff)
    certs+=int(mask.sum());fallback+=int((~mask).sum());total+=len(K)
   j=next(j for j,i in enumerate(cand)if K[i]==full["chosen"][len(selected)]);selected.append(j)
   S+=C[j,:,0,None]*E[j,0,None,:]+C[j,:,1,None]*E[j,1,None,:];B+=C[j,:,0,None]*known_E[j,0,None,:]+C[j,:,1,None]*known_E[j,1,None,:]
   U=np.nextafter(U+update_bound(C[j],off_E[j]),np.inf);lastclear.append(int(certified(B,yl,U).sum()))
 return dict(raw=path.name,raw_sha256=H.hexdigest(),actual_projector_sha=snap["projector_sha"],arm=terminal["arm"],baseline_certified=baseline_cert,probe_count=len(K),baseline_upper_min=float(base_bound.min()),baseline_upper_max=float(base_bound.max()),actual_omitted_baseline_max=float(base_scores[:,O].max()),candidate_probe_total=total,certified=certs,exact_fallback_required=fallback,max_certified_margin_delta=maxdelta,chosen_stage_certified=lastclear,stream_build_s=build,stream_peak_chunk_bytes=peak,stream_vs_dense_bound_delta=bound_delta,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print(r)
if __name__=="__main__":main()
