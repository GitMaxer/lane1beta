"""Actual post-wake native W and read-feature decomposition; post-hoc."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from diagnose import sha,dec,score,margin,read_panel
def run(path):
 H=hashlib.sha256();W0=None;W1=None;end=0;forecast=None;pending=None;latest=None;pr={};P={};t=None;updates=[]
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="wake_projector_chunk":
   if W0 is None:W0=torch.empty((516,50257),dtype=torch.float32)
   assert d["left"]==end and d["right"]==min(end+4096,50257)
   W0[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="probe_recovery":
   assert d["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"and d["authority"] and d["source"]not in pr
   pr[d["source"]]=dict(x=dec(d["feature"]).astype(np.float64),target=d["target"],projector=d["projector_sha"])
  elif st=="wake_debt_forecast":
   assert end==50257 and forecast is None and d["projector_sha"]==data_sha256(W0)and len(pr)==18 and all(r["projector"]==d["projector_sha"]for r in pr.values())
   forecast=d;W1=W0.clone()
  elif st=="panel" and d["tag"]in ("post","debt"):
   k=d["tag"],d["key"];assert k not in P;P[k]=read_panel(d)
  elif st=="margin_guard" and W1 is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP")
   assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"] and pending is None
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.
   assert sha(e.numpy())==d["native_error_sha"]
   wb=sha(W1.numpy());assert wb==d["teacher_w_before"]
   z=torch.from_numpy(dec(d["projected"]));tile=max(1,(4<<20)//(4*W1.shape[1]))
   for lo in range(0,W1.shape[0],tile):W1[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=d["gain"])
   pending=(d["lesson_id"],d["role"],wb,sha(W1.numpy()));updates.append(dict(source=sid,role=d["role"],gain=d["gain"],weight_before=wb,weight_after=pending[-1]))
  elif st=="writer" and W1 is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W1.numpy())
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and forecast and len(pr)==18 and pending is None
 K=sorted(pr);Q=np.stack([pr[k]["x"]for k in K]);y=np.array([pr[k]["target"]for k in K]);S0=score(W0,Q);S1=score(W1,Q);a=margin(S0,y);b=margin(S1,y);f=forecast["decision"];positive=a>0;floor=np.clip(a,0.,.05)
 assert K==f["keys"]and np.max(np.abs(a-f["before"]))<1e-10
 pred=np.array(f["after"]);util=lambda m:float(-np.logaddexp(0.,-m).sum()-4*np.maximum(floor-m,0.)[positive].sum()+np.logaddexp(0.,-a).sum())
 c=dict(predicted_utility=f["utility"],actual_frozen_utility=util(b),predicted_crossings=f["predicted_crossings"],actual_frozen_crossings=int(np.sum(positive&(b<=0))),predicted_floor_losses=f["predicted_floor_losses"],actual_frozen_floor_losses=int(np.sum(positive&(b<floor-1e-8))),forecast_mae=float(np.mean(np.abs(pred-b))),forecast_correlation=float(np.corrcoef(pred-a,b-a)[0,1])if np.linalg.norm(b-a)>1e-10 else None)
 assert abs(util(pred)-f["utility"])<1e-8
 L=sorted(k for tag,k in P if tag=="post");assert len(L)==18 and set(P)=={(tag,k)for tag in ("post","debt")for k in L}
 X=np.stack([P["post",k]["x"]for k in L]);Y=np.stack([P["debt",k]["x"]for k in L]);yy=np.array([P["post",k]["target"]for k in L]);assert all(P["post",k]["target"]==P["debt",k]["target"]for k in L)
 s00=score(W0,X);s01=score(W0,Y);s10=score(W1,X);s11=score(W1,Y)
 err=max(float(np.max(np.abs(s00-np.stack([P["post",k]["scores"]for k in L])))),float(np.max(np.abs(s11-np.stack([P["debt",k]["scores"]for k in L])))))
 assert err<3e-5
 h0,h1,w1,actual=(margin(s,yy)for s in (s00,s01,s10,s11));R=[]
 for j,k in enumerate(L):
  p,q=P["post",k],P["debt",k];assert p["first_correct"]==bool(h0[j]>0)and q["first_correct"]==bool(actual[j]>0)
  we=.5*((w1[j]-h0[j])+(actual[j]-h1[j]));re=.5*((h1[j]-h0[j])+(actual[j]-w1[j]))
  R.append(dict(key=k,before_exact=p["exact"],after_exact=q["exact"],before_first=p["first_correct"],after_first=q["first_correct"],m00=float(h0[j]),m01=float(h1[j]),m10=float(w1[j]),m11=float(actual[j]),weight_effect=float(we),read_effect=float(re),read_cos=float(X[j]@Y[j]/(np.linalg.norm(X[j])*np.linalg.norm(Y[j])))))
 return dict(status="EXACT_WAKE_FORECAST_ACTUAL_W_READ_CALIBRATION",arm=t["arm"],seed=t["seed"],raw_sha256=H.hexdigest(),actual_updates=updates,W0_sha=sha(W0.numpy()),W1_sha=sha(W1.numpy()),source_metrics=c,source_rows=[dict(source=k,initial=float(a[i]),predicted=float(pred[i]),real_actual_frozen=float(b[i]))for i,k in enumerate(K)],held=R,actual_score_max_error=err,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:
  h=r["held"];print(r["arm"],'updates',len(r["actual_updates"]),r["source_metrics"],'held',dict(mean_weight_abs=float(np.mean([abs(v["weight_effect"])for v in h])),mean_read_abs=float(np.mean([abs(v["read_effect"])for v in h])),mean_read_cos=float(np.mean([v["read_cos"]for v in h])),first_lost=sum(v["before_first"]and not v["after_first"]for v in h),first_recovered=sum(not v["before_first"]and v["after_first"]for v in h)),flush=True)
if __name__=="__main__":main()
