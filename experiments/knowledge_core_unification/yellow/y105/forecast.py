"""Actual native STOP clone counterfactual, independent represented full scores."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import _update_projector
from diagnose import sha,dec,score,margin
from joint_relaxed import choose
def run(path):
 H=hashlib.sha256();W=None;end=0;anchor=None;pending=None;latest=None;pr={};Q=None;targets=None;keys=None;S=None;bank={};results=[];t=None;chain=0
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   if W is None:W=torch.empty((516,50257),dtype=torch.float32)
   assert d["left"]==end and d["right"]==min(end+4096,50257)
   W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="all_rival_probe":
   assert d["kind"]=="actual_current_training_probe" and d["source"]not in pr
   pr[d["source"]]=dict(x=dec(d["feature"]).astype(np.float64),target=d["target"])
  elif st=="projector_chain_anchor":
   assert end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W)and len(pr)==36
   anchor=d;keys=sorted(pr);Q=np.stack([pr[k]["x"]for k in keys]);targets=np.array([pr[k]["target"]for k in keys]);S=score(W,Q)
  elif st=="margin_guard" and anchor is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP")
   assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"] and pending is None
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   wb=sha(W.numpy());assert wb==d["teacher_w_before"]
   x=dec(d["feature"]).astype(np.float64);z=dec(d["projected"]).astype(np.float64);g=d["gain"];ed=e.numpy().astype(np.float64)
   if pos==0:bank[sid]=(x,d["target"])
   else:
    assert d["target"]==50256 and list(bank)==[r["source"]for r in d["records"]]
    X=np.stack([bank[k][0]for k in bank]);cols=np.array([bank[k][1]for k in bank]);orig=(X*(W[:,cols].double().numpy()-W[:,50256:50257].double().numpy()).T).sum(1)
    assert np.max(np.abs(orig-[r["before"]for r in d["records"]]))<1e-10
    for i,r in enumerate(d["records"]):assert r["feature_sha"]==sha(X[i].astype(np.float32)) and r["target"]==cols[i]
    posold=orig>0;f0=np.clip(orig,0.,.05);A=g*(ed[cols[posold]]-ed[50256])[:,None]*X[posold];b=(f0-orig)[posold]
    variants={str(f):choose(x,z,Q,S,targets,ed,g,A,b,f)for f in (.001,.01,.025,.05)}
    meta={k:v[2]for k,v in variants.items()}
    m=margin(S,targets);f=np.clip(m,0.,.05);positive=m>0;own0=margin(score(W,x[None,:]),np.array([50256]))[0]
    cases={}
    for name,q in [("original",z)]+[(r,v[0])for r,v in variants.items()]:
     pred=margin(S+g*np.outer(Q@q,ed),targets);W2=W.clone()
     _update_projector(W2,torch.from_numpy(q.astype(np.float32)),e,g,optimizer="sgd",weight_decay=0.)
     actual=margin(score(W2,Q),targets);orig_after=(X*(W2[:,cols].double().numpy()-W2[:,50256:50257].double().numpy()).T).sum(1)
     own=margin(score(W2,x[None,:]),np.array([50256]))[0];del W2
     delta=float(np.max(np.abs(actual-pred)));assert delta<3e-5
     loss=int(np.sum(positive&(actual<f-3e-5)));cross=int(np.sum(positive&(actual<=0)));oldloss=int(np.sum(posold&(orig_after<f0-3e-5)));strictloss=loss
     if name!="original":loss=int(np.sum(positive&(actual<np.clip(m,0.,float(name))-3e-5)))
     if name!="original":assert loss==0 and oldloss==0
     cases[name]=dict(source_floor_losses=loss,strict_floor_losses=strictloss,source_crossings=cross,original_teacher_losses=oldloss,STOP_margin_gain=float(own-own0),teacher_dot=float(x@q),norm=float(np.linalg.norm(q)),rounding_delta=delta)
    results.append(dict(lesson_id=d["lesson_id"],source=sid,solver=meta,cases=cases))
   zt=torch.from_numpy(z.astype(np.float32));tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(zt[lo:lo+tile],e),alpha=g)
   pending=(d["lesson_id"],d["role"],wb,sha(W.numpy()));chain+=1;S=score(W,Q)
  elif st=="writer" and anchor is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W.numpy())
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and anchor and pending is None and len(results)>0
 return dict(status="EXACT_CURRENT_W_CLONE_RELAXED_STOP_FORECAST",raw_sha256=H.hexdigest(),seed=t["seed"],arm=t["arm"],actual_chain_updates=chain,candidates=results,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[run(p)for p in a.raw]
 with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
 for r in out:
  print(r["arm"],{k:{m:sum(x["cases"][k][m]for x in r["candidates"])for m in ("source_floor_losses","strict_floor_losses","source_crossings","original_teacher_losses","STOP_margin_gain","teacher_dot","norm")}for k in ("original","0.001","0.01","0.025","0.05")},flush=True)
if __name__=="__main__":main()
