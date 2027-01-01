"""Actual paired source-only STOP metaplastic dose forecasts on native W clones."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import _update_projector
from diagnose import sha,dec,score,margin
def run(path):
 H=hashlib.sha256();W=None;end=0;anchor=None;pending=None;latest=None;pr={};terminal={};bank={};results=[];t=None;chain=0
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   if W is None:W=torch.empty((516,50257),dtype=torch.float32)
   assert d["left"]==end and d["right"]==min(end+4096,50257)
   W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="all_rival_probe":pr[d["source"]]=dict(x=dec(d["feature"]).astype(np.float64),target=d["target"])
  elif st=="paired_source_probe"and d["phase"]=="pre":
   v=d["positions"]["1"]
   if v["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION":
    assert d["authority"] and v["target"]==50256 and v["prefix"]==d["target"][:1] and d["decision_ids"][:1]==v["prefix"]and v["winner"]==50256 and d["learned_EOS"]
    x=dec(v["feature"]);assert data_sha256(torch.from_numpy(x))==v["feature_digest"]
    terminal[d["source"]]=x.astype(np.float64)
  elif st=="projector_chain_anchor":
   assert end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W)and len(pr)==36 and len(terminal)>0
   anchor=d;K=sorted(pr);Q=np.stack([pr[k]["x"]for k in K]);y=np.array([pr[k]["target"]for k in K]);T=sorted(terminal);Qstop=np.stack([terminal[k]for k in T]);ys=np.full(len(T),50256)
  elif st=="margin_guard" and anchor is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP")
   assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"] and pending is None
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   wb=sha(W.numpy());assert wb==d["teacher_w_before"]
   x=dec(d["feature"]).astype(np.float64);z=dec(d["projected"]).astype(np.float64);g=d["gain"]
   if pos==0:bank[sid]=(x,d["target"])
   else:
    assert d["target"]==50256 and list(bank)==[r["source"]for r in d["records"]]
    X=np.stack([bank[k][0]for k in bank]);cols=np.array([bank[k][1]for k in bank]);orig=(X*(W[:,cols].double().numpy()-W[:,50256:50257].double().numpy()).T).sum(1)
    assert np.max(np.abs(orig-[r["before"]for r in d["records"]]))<1e-10
    posold=orig>0;f0=np.clip(orig,0.,.05)
    S=score(W,Q);Sstop=score(W,Qstop);m=margin(S,y);ms=margin(Sstop,ys);f=np.clip(m,0.,.05);fs=np.clip(ms,0.,.05);positive=m>0;ps=ms>0
    own_i=T.index(sid)if sid in terminal else None;own_margin=float(ms[own_i])if own_i is not None else None
    # Fixed conservative criterion from observed source STOP at actual
    # current pre-update W; not a confidence guarantee under future drift.
    eligible=own_margin is not None and own_margin>=1.
    cases={}
    for name,factor in (("original",1.),("selective25",.25 if eligible else 1.),("uniform25",.25),("selective0",0. if eligible else 1.)):
     v=z*factor;W2=W.clone();_update_projector(W2,torch.from_numpy(v.astype(np.float32)),e,g,optimizer="sgd",weight_decay=0.)
     a=margin(score(W2,Q),y);b=margin(score(W2,Qstop),ys)
     oa=(X*(W2[:,cols].double().numpy()-W2[:,50256:50257].double().numpy()).T).sum(1);del W2
     own_after=float(b[own_i])if own_i is not None else None
     loss=int(np.sum(positive&(a<f-3e-5)));cross=int(np.sum(positive&(a<=0)));stoploss=int(np.sum(ps&(b<fs-3e-5)));stopcross=int(np.sum(ps&(b<=0)));origloss=int(np.sum(posold&(oa<f0-3e-5)))
     assert origloss==0
     cases[name]=dict(factor=factor,source_ONSET_floor_losses=loss,source_ONSET_crossings=cross,source_STOP_floor_losses=stoploss,source_STOP_crossings=stopcross,original_teacher_losses=origloss,own_STOP_margin_after=own_after,own_STOP_gain=(own_after-own_margin)if own_margin is not None else None,norm=float(np.linalg.norm(v)))
    results.append(dict(source=sid,lesson_id=d["lesson_id"],own_current_STOP_margin=own_margin,eligible=bool(eligible),cases=cases))
   zt=torch.from_numpy(z.astype(np.float32));tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(zt[lo:lo+tile],e),alpha=g)
   pending=(d["lesson_id"],d["role"],wb,sha(W.numpy()));chain+=1
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W.numpy())
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and anchor and pending is None and len(results)>0
 return dict(status="EXACT_CURRENT_W_CLONE_TERMINAL_BUDGET_FORECAST",raw_sha256=H.hexdigest(),seed=t["seed"],arm=t["arm"],actual_chain_updates=chain,original_source_ONSET=len(pr),original_source_STOP=len(terminal),candidates=results,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 R=r["candidates"];print('eligible',sum(x["eligible"]for x in R),len(R),{k:{m:sum(x["cases"][k][m]or 0 for x in R)for m in ("source_ONSET_floor_losses","source_ONSET_crossings","source_STOP_floor_losses","source_STOP_crossings","original_teacher_losses","own_STOP_gain","norm")}for k in ("original","selective25","uniform25","selective0")},flush=True)
if __name__=="__main__":main()
