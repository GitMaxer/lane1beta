"""Enumerate all eight historical credit event subsets, training source only."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from diagnose import sha,dec,score,margin
def run(path):
 H=hashlib.sha256();W=None;end=0;last=None;hist={};pr={};forecast=None;actual={};t=None;wake=None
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
  elif st=="wake_debt_forecast":
   assert end==50257 and d["projector_sha"]==data_sha256(W);forecast=d
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and t["arm"]=="debt"and forecast and len(hist)==36 and len(pr)==18 and len(actual)==4 and wake is not None
 K=sorted(pr);Q=np.stack([pr[k][0]for k in K]);y=np.array([pr[k][1]for k in K]);S=score(W,Q);m=margin(S,y);positive=m>0;f=np.clip(m,0.,.05);d=forecast["decision"]
 assert K==d["keys"]and np.max(np.abs(m-d["before"]))<1e-10
 ids=[(k,pos)for k in d["debt"]for pos in (0,1)]
 # Source-pinned diagnostic: native SpikingLanguageLoop default
 # learning_rate=.1, Flat._language_learning_gain() min(2.2,2.2*f_mod)
 # and native cap2.5. Future LIVE caller must attest actual rate.
 gain=.1*min(2.5,max(0.,min(2.2,2.2*wake["f_mod"])))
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
 assert maxerr<1e-10 
 amask=sum(1<<i for i,k in enumerate(ids)if k in actual)
 mixed=S.copy();real=S.copy()
 for k in actual:
  x,e,g=hist[k];_,_,ga=actual[k];mixed+=ga*np.outer(Q@x,e)
  x,e,g=actual[k];real+=g*np.outer(Q@x,e)
 M=sum(D)*.5+S;rows=list(R.values());by=[]
 for n in range(9):
  rr=[v for v in rows if v["count"]==n]
  by.append(dict(scored_positions=n,subsets=len(rr),positive_utility=sum(v["utility"]>1e-6 for v in rr),admissible=sum(v["utility"]>1e-6 and v["floor_losses"]==0 for v in rr),utility_min=min(v["utility"]for v in rr),utility_max=max(v["utility"]for v in rr),mean_utility=float(np.mean([v["utility"]for v in rr]))))
 return dict(status="EXACT_CURRENT_WAKE_GAIN_EVENT_MASK_FRONTIER",raw_sha256=H.hexdigest(),seed=t["seed"],ids=ids,actual_mask=amask,observed_f_mod=wake["f_mod"],source_default_rate=.1,hypothetical_initial_wake_gain=gain,actual_mask_historical=R[amask],actual_mask_gain_matched=metrics(mixed),actual_gradient_forecast=metrics(real),full_historical=R[255],half_expected_score=metrics(M),uniform_mask_expected_utility=float(np.mean([v["utility"]for v in rows])),gray_direct_max_error=maxerr,counts=by,all_masks=rows,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print({k:{a:v for a,v in r[k].items()if a!="margins"}for k in ("actual_mask_historical","actual_mask_gain_matched","actual_gradient_forecast","full_historical","half_expected_score")});print(r["counts"])
if __name__=="__main__":main()
