"""Exact event-availability and dose-box robustness of observed source forecasts.
Post-hoc native source-only analysis; no live controller or held labels.
"""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from diagnose import sha,dec,score,margin
def box_margin_lower(scores, deltas, target, lo=0., hi=1.):
 # min over all independent gains in [lo,hi], for every possible rival.
 # min_a min_j commute; each pairwise affine difference reaches min at a corner.
 assert 0.<=lo<=hi and scores.ndim==2 and target.shape==(scores.shape[0],)
 ix=np.arange(len(target));gap=scores[ix,target,None]-scores
 for d in deltas:
  assert d.shape==scores.shape
  delta=d[ix,target,None]-d
  gap+=np.minimum(lo*delta,hi*delta)
 gap[ix,target]=np.inf
 return gap.min(axis=1)
def run(path):
 H=hashlib.sha256();W=None;end=0;last=None;hist={};pr={};forecast=None;actual={};t=None;wake=None;current_forecast=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":last=d
  elif st=="margin_guard":
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");assert last["source"]==sid and last["pos"]==pos and last["eventful"]
   raw=base64.b64decode(last["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==last["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   dst=hist if forecast is None else actual
   assert (sid,pos)not in dst;dst[sid,pos]=(dec(d["projected"]).astype(np.float64),e.numpy().astype(np.float64),d["gain"])
  elif st=="probe_recovery":
   assert d["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"and d["authority"];pr[d["source"]]=(dec(d["feature"]).astype(np.float64),d["target"])
  elif st=="wake_projector_chunk":
   if W is None:W=torch.empty((516,50257),dtype=torch.float32)
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="wake_ready":wake=d
  elif st=="current_wake_gain_forecast":current_forecast=d
  elif st=="wake_debt_forecast":
   assert end==50257 and d["projector_sha"]==data_sha256(W);forecast=d
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and t["arm"] in ("debt","current_guard") and forecast and len(pr)==18 and len(actual)>0 and wake is not None and current_forecast is not None
 K=sorted(pr);Q=np.stack([pr[k][0]for k in K]);y=np.array([pr[k][1]for k in K]);S=score(W,Q);m=margin(S,y);positive=m>0;f=np.clip(m,0.,.05);d=forecast["decision"]
 assert K==d["keys"]and np.max(np.abs(m-d["before"]))<1e-10
 ids=[(k,pos)for k in d["debt"]for pos in (0,1)]
 # Current physiological native rate is independently receipted,
 # not the future realized gain or a source default assumption.
 gain=current_forecast["effective_gain"]
 assert current_forecast["projector_sha"]==forecast["projector_sha"] and current_forecast["debt"]==d["debt"]
 assert abs(gain-current_forecast["learning_rate"]*min(2.5,max(0.,current_forecast["task_modulation"])))<1e-12
 assert all(k in hist for k in ids)
 D=[gain*np.outer(Q@z,e)for z,e,g in (hist[k]for k in ids)]
 def metrics(A):
  a=margin(A,y);u=float(-np.logaddexp(0.,-a).sum()-4*np.maximum(f-a,0.)[positive].sum()+np.logaddexp(0.,-m).sum())
  return dict(utility=u,floor_losses=int(np.sum(positive&(a<f-1e-8))),crossings=int(np.sum(positive&(a<=0))),margins=a.tolist())
 # Gray code exact subset traversal with independent checkpoint direct sum.
 A=S.copy();R={};prev=0;maxerr=0.
 for j in range(256):
  mask=j^(j>>1)
  if j:
   x=prev^mask;i=x.bit_length()-1;A+=D[i]if mask&(1<<i)else -D[i]
  v=metrics(A);v["mask"]=mask;v["count"]=mask.bit_count();R[mask]=v
  if mask in (0,15,85,170,255):
   direct=S.copy()
   for i,z in enumerate(D):
    if mask&(1<<i):direct+=z
   maxerr=max(maxerr,float(np.max(np.abs(A-direct))))
  prev=mask
 assert maxerr<1e-10 and abs(R[255]["utility"]-current_forecast["decision"]["utility"])<1e-8 
 amask=sum(1<<i for i,k in enumerate(ids)if k in actual)
 mixed=S.copy();real=S.copy();feature_only=S.copy();error_only=S.copy();gradients=[]
 def cosine(a,b):
  n=np.linalg.norm(a)*np.linalg.norm(b)
  return float(a@b/n) if n>0 else None
 for k in actual:
  x,e,g=hist[k];xa,ea,ga=actual[k];mixed+=ga*np.outer(Q@x,e)
  feature_only+=ga*np.outer(Q@xa,e);error_only+=ga*np.outer(Q@x,ea)
  real+=ga*np.outer(Q@xa,ea)
  gradients.append(dict(source=k[0],position=k[1],historical_gain=g,actual_gain=ga,feature_cosine=cosine(x,xa),native_error_cosine=cosine(e,ea),source_projection_cosine=cosine(Q@x,Q@xa),historical_feature_norm=float(np.linalg.norm(x)),actual_feature_norm=float(np.linalg.norm(xa)),historical_error_norm=float(np.linalg.norm(e)),actual_error_norm=float(np.linalg.norm(ea))))
 fact=dict(historical_at_actual_gains=metrics(mixed),actual_feature_only=metrics(feature_only),actual_error_only=metrics(error_only),actual_both=metrics(real),events=gradients)
 u00,u10,u01,u11=(fact[k]["utility"]for k in ("historical_at_actual_gains","actual_feature_only","actual_error_only","actual_both"))
 fact["utility_change_feature_shapley"]=.5*((u10-u00)+(u11-u01))
 fact["utility_change_error_shapley"]=.5*((u01-u00)+(u11-u10))
 assert abs(fact["utility_change_feature_shapley"]+fact["utility_change_error_shapley"]-(u11-u00))<1e-10
 M=sum(D)*.5+S;rows=list(R.values());by=[]
 for n in range(9):
  rr=[v for v in rows if v["count"]==n]
  by.append(dict(scored_positions=n,subsets=len(rr),positive_utility=sum(v["utility"]>1e-6 for v in rr),admissible=sum(v["utility"]>1e-6 and v["floor_losses"]==0 for v in rr),utility_min=min(v["utility"]for v in rr),utility_max=max(v["utility"]for v in rr),mean_utility=float(np.mean([v["utility"]for v in rr]))))
 subsets=[]
 for smask in range(1,16):
  mask=sum(3<<(2*i)for i in range(4)if smask&(1<<i))
  rr=[v for j,v in R.items() if j&~mask==0]
  nominal=R[mask]
  active=[D[i]for i in range(8)if mask&(1<<i)]
  box=box_margin_lower(S,active,y)
  corners=np.min([v["margins"]for v in rr],axis=0)
  assert np.max(np.abs(box-corners))<1e-10
  double=box_margin_lower(S,active,y,hi=2.)
  nonempty=[v for v in rr if v["mask"]]
  subsets.append(dict(box_corner_max_error=float(np.max(np.abs(box-corners))),box_floor_losses=int(np.sum(positive&(box<f-1e-8))),double_gain_stress_floor_losses=int(np.sum(positive&(double<f-1e-8))),min_nonempty_utility=min(v["utility"]for v in nonempty),all_nonempty_events_positive=all(v["utility"]>1e-6 and v["floor_losses"]==0 for v in nonempty),source_mask=smask,source_ids=[d["debt"][i]for i in range(4)if smask&(1<<i)],nominal_utility=nominal["utility"],nominal_floor_losses=nominal["floor_losses"],nominal_crossings=nominal["crossings"],nonempty_event_masks=len(rr)-1,positive_event_masks=sum(v["utility"]>1e-6 for v in rr),admissible_event_masks=sum(v["utility"]>1e-6 and v["floor_losses"]==0 for v in rr),min_utility=min(v["utility"]for v in rr),max_floor_losses=max(v["floor_losses"]for v in rr),nominal_admissible=bool(nominal["utility"]>1e-6 and nominal["floor_losses"]==0),all_events_nonnegative=bool(all(v["utility"]>=-1e-8 and v["floor_losses"]==0 for v in rr))))
 return dict(status="EXACT_CURRENT_WAKE_GAIN_BOX_ROBUSTNESS_FRONTIER",arm=t["arm"],raw_sha256=H.hexdigest(),seed=t["seed"],ids=ids,actual_mask=amask,observed_f_mod=wake["f_mod"],observed_learning_rate=current_forecast["learning_rate"],observed_initial_wake_gain=gain,actual_mask_historical=R[amask],actual_mask_gain_matched=metrics(mixed),actual_gradient_forecast=metrics(real),gradient_factorization=fact,full_historical=R[255],half_expected_score=metrics(M),uniform_mask_expected_utility=float(np.mean([v["utility"]for v in rows])),gray_direct_max_error=maxerr,counts=by,source_subsets=subsets,all_masks=rows,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print({k:{a:v for a,v in r[k].items()if a!="margins"}for k in ("actual_mask_historical","actual_mask_gain_matched","actual_gradient_forecast","full_historical","half_expected_score")});print("source subsets",[{k:x[k]for k in ("source_mask","nominal_utility","nominal_floor_losses","nominal_admissible","all_events_nonnegative","box_floor_losses","double_gain_stress_floor_losses","min_nonempty_utility")}for x in r["source_subsets"]])
if __name__=="__main__":main()
