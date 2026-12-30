"""Independent actual wake full-vocabulary gate arithmetic and dose."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def req(v,m):
 if not v:raise RuntimeError(m)
def arr(r):
 b=base64.b64decode(r["b64"],validate=True);req(hashlib.sha256(b).hexdigest()==r["sha256"],"actual array digest")
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).copy()
def margins(A,y):
 return np.array([a[t]-max(float(a[:t].max())if t else -np.inf,float(a[t+1:].max())if t+1<len(a)else -np.inf)for a,t in zip(A,y)])
def run(path):
 H=hashlib.sha256();W=np.empty((516,50257),np.float32);end=0;last=None;hist={};probes={};pairs={};qualified={};cb=[];forecast=None;gainfore=None;inventory=None;phys=[];sens=[];panels={};t=None;teacher=[]
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);s=d["stage"]
  if s=="relation_token_result":last=d
  elif s=="margin_guard" and forecast is None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");req(last["source"]==sid and last["pos"]==pos and last["eventful"],"actual scored original source")
   b=base64.b64decode(last["score_f32_b64"],validate=True);req(hashlib.sha256(b).hexdigest()==last["score_f32_sha256"],"full original score")
   e=-torch.softmax(torch.tensor(np.frombuffer(b,np.float32).copy()),dim=0);e[d["target"]]+=1.;req(hashlib.sha256(e.numpy().tobytes()).hexdigest()==d["native_error_sha"],"independent exact native CE")
   hist.setdefault(sid,{})[pos]=(arr(d["projected"]).astype(np.float64),e.numpy().astype(np.float64),d["gain"],d["target"])
  elif s=="native_pair_credit":
   if forecast is None:pairs[d["pair_id"]]=d
   else:teacher.append(d)
  elif s=="actual_swr_callback":cb.append(d)
  elif s=="wake_ready":phys.append(d)
  elif s=="probe_recovery":probes[d["source"]]=d
  elif s=="wake_projector_chunk":
   req(d["left"]==end and d["right"]==min(end+4096,50257),"contiguous exact current W")
   W[:,end:d["right"]]=arr(d["weight"]);end=d["right"]
  elif s=="historical_position_inventory":inventory=d
  elif s=="wake_debt_forecast":forecast=d
  elif s=="current_wake_gain_forecast":gainfore=d
  elif s=="sensory_control":sens.append(d)
  elif s=="panel":panels[d["tag"],d["key"]]=d
  elif s=="terminal":t=d
 req(t and t["status"]=="COMPLETE"and len(phys)==1 and end==50257 and forecast is not None and gainfore is not None and forecast["projector_sha"]==data_sha256(torch.from_numpy(W)),"actual true wake full projector")
 req(len(hist)==len(probes)==18 and set(hist)==set(probes)and all(0 in v and set(v)<={0,1}for v in hist.values())and len(cb)==4 and all(c["source_eligible"]and c["apical_write_permitted"]and c["apical_updates"]==2 and c["trace_before"]==c["trace_after"]and c["native_resolved"]==c["row"] for c in cb),"original current source and callback inventory")
 debt=[c["source"]for c in cb];req(debt==forecast["debt"]==t["debt"]and forecast["clock"]==phys[0]["tick"] and phys[0]["f_mod"]>0 and t["clock"]==phys[0]["tick"]+40,"actual native wake matched dose")
 unavailable=[];X=[];y=[];K=sorted(hist);missing=[]
 for k in K:
  p=probes[k];a=pairs[p["acquired_pair"]];req(a["lesson_id"].split("-",2)[2]==k and a["actual"][0]["target_token_id"]==p["target"]==hist[k][0][3],"actual original source-bound target")
  for pos in (0,1):
   if pos not in hist[k]:
    r=a["actual"][pos];req(pos==1 and r["loss_status"]=="eventless" and not r["mesh_event_available"],"actual observed absent STOP")
    missing.append(dict(source=k,position=pos,pair_id=p["acquired_pair"],loss_status=r["loss_status"],mesh_event_available=r["mesh_event_available"]))
  if p["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ":
   req(p["authority"] and p["projector_sha"]==forecast["projector_sha"] and p["feature_digest"]==data_sha256(torch.from_numpy(arr(p["feature"]))),"actual current source read feature")
   X.append(arr(p["feature"]).astype(np.float64));y.append(p["target"])
  else:req(p["status"]=="UNAVAILABLE_ACTUAL_ONSET","explicit source abstention");unavailable.append(k)
 req(inventory and inventory["source_count"]==18 and inventory["scored_positions"]==sum(len(v)for v in hist.values())and inventory["missing"]==missing,"exact observed history inventory")
 incomplete=[r for r in missing if r["source"]in debt]
 d=forecast["decision"];cg=gainfore["decision"];rate=gainfore["learning_rate"];fmod=gainfore["f_mod"];mod=gainfore["task_modulation"];gain=gainfore["effective_gain"]
 req(t["seed"] in (3491,3511) and gainfore["clock"]==forecast["clock"] and gainfore["projector_sha"]==forecast["projector_sha"]and gainfore["debt"]==debt and gainfore["arm"]==t["arm"]and fmod==phys[0]["f_mod"] and abs(mod-min(2.2,2.2*fmod))<1e-12 and rate>0 and abs(gain-rate*min(2.5,max(0.,mod)))<1e-12,"observed current native wake gain contract")
 if unavailable:req(d["status"]==cg["status"]=="ABSTAIN_CURRENT_PROBE_UNAVAILABLE"and d["unavailable"]==cg["unavailable"]==unavailable,"no fabricated source probe")
 elif incomplete:req(d["status"]==cg["status"]=="ABSTAIN_HISTORY_POSITION_UNAVAILABLE"and d["missing"]==cg["missing"]==incomplete,"no fabricated historical position")
 else:
  X=np.stack(X);y=np.array(y);S=np.empty((18,50257),np.float64)
  for lo in range(0,50257,4096):S[:,lo:lo+4096]=X@W[:,lo:lo+4096].astype(np.float64)
  A=S.copy();m=margins(S,y);f=np.clip(m,0.,.05);positive=m>0
  for k in debt:
   for z,e,g,_ in hist[k].values():
    for i,x in enumerate(X):A[i]+=g*float(x@z)*e
  a=margins(A,y);u=float(-sum(np.logaddexp(0.,-a))-4*sum(np.maximum(f-a,0.)[positive])+sum(np.logaddexp(0.,-m)));loss=int(((a<f-1e-8)&positive).sum())
  status="PROPOSE_CURRENT_VALIDATION"if u>1e-6 and loss==0 else "ABSTAIN_NONPOSITIVE"if u<=1e-6 else "ABSTAIN_PREDICTED_FLOOR"
  req(status==d["status"]and abs(u-d["utility"])<1e-9 and np.max(np.abs(a-d["after"]))<1e-10 and loss==d["predicted_floor_losses"],"independent all-vocab forecast")
  C=S.copy()
  for k in debt:
   for z,e,_,_ in hist[k].values():
    for i,x in enumerate(X):C[i]+=gain*float(x@z)*e
  a=margins(C,y);u=float(-sum(np.logaddexp(0.,-a))-4*sum(np.maximum(f-a,0.)[positive])+sum(np.logaddexp(0.,-m)));loss=int(((a<f-1e-8)&positive).sum())
  status="PROPOSE_CURRENT_VALIDATION"if u>1e-6 and loss==0 else "ABSTAIN_NONPOSITIVE"if u<=1e-6 else "ABSTAIN_PREDICTED_FLOOR"
  req(status==cg["status"]and abs(u-cg["utility"])<1e-9 and np.max(np.abs(a-cg["after"]))<1e-10 and loss==cg["predicted_floor_losses"],"independent exact current wake-gain forecast")
 selected=cg if t["arm"]=="current_guard"else d;req(selected==gainfore["selected_decision"],"fixed forecast choice")
 paid=t["arm"]=="debt" or t["arm"]in ("historical_guard","current_guard")and selected["status"]=="PROPOSE_CURRENT_VALIDATION"
 req(t["postwake_train_ticks"]==(40 if paid else 0)and len(teacher)==(4 if paid else 0)and len(sens)==(0 if paid else 1),"actual debt or sensory physical dose")
 if paid:req([r["lesson_id"].split("-",2)[2]for r in teacher]==debt,"actual callback source lesson identity")
 else:req(sens[0]["start"]==phys[0]["tick"]+1 and sens[0]["end"]==t["clock"] and len(sens[0]["values"])==40,"actual matched sensory ticks")
 P={k:r for k,r in panels.items()if k[0]in ("pre","post","debt")};req(len(P)==54,"complete independent held panels")
 for tag in ("pre","post","debt"):req(sum(bool(r["exact"])for (q,k),r in P.items()if q==tag)==t[tag+"_exact"],"terminal actual held result")
 return dict(status="INDEPENDENT_Y129_WAKE_FORECAST_PASS",raw_sha256=H.hexdigest(),arm=t["arm"],seed=t["seed"],forecast=selected["status"],historical_status=d["status"],current_status=cg["status"],effective_gain=gain,paid=paid,pre=t["pre_exact"],wake=t["post_exact"],final=t["debt_exact"],retained=t["retained"],clock=t["clock"],execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r)
if __name__=="__main__":main()
