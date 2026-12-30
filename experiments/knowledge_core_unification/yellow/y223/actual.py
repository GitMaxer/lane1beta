"""Independent chronological recovery floor, actual full W and original STOP receipts."""
import argparse,base64,hashlib,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/k) for k in ("y208","y209")]
from direction import intervals
from dual import solve
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dec(r):
 b=base64.b64decode(r["b64"],validate=True);req(hashlib.sha256(b).hexdigest()==r["sha256"],"actual array");return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).copy()
def score(W,X):
 A=np.empty((len(X),50257),np.float64)
 for lo in range(0,50257,4096):A[:,lo:lo+4096]=X@W.numpy()[:,lo:lo+4096].astype(np.float64)
 return A
def margin(S,y):
 a=S.copy();v=a[np.arange(len(y)),y].copy();a[np.arange(len(y)),y]=-np.inf
 return v-a.max(1)
def independent_cap(S,D,y,eligible,f):
 """Independent per-source all-rival interval intersection."""
 m=margin(S,y);floor=np.minimum(m,f);bounds=[]
 for i in np.flatnonzero(eligible):
  rivals=np.arange(S.shape[1])!=y[i]
  delta=D[i,y[i]]-D[i];bad=rivals&(delta<0)
  if np.any(bad):
   bounds.append(float(np.min(np.maximum((S[i,y[i]]-S[i,bad])-floor[i]-1e-7,0.)/(-delta[bad]))))
 return min(1.,max(0.,min(bounds)-1e-10))if bounds else 1.
def stop_probe(W,X,y,S,m,x,z,e,g,positive,teacher,keys,lesson):
 def clone(q):
  T=W.clone();zt=torch.from_numpy(np.asarray(q,dtype=np.float32));tile=max(1,(4<<20)//(4*T.shape[1]))
  for lo in range(0,T.shape[0],tile):T[lo:lo+tile].add_(torch.outer(zt[lo:lo+tile],e),alpha=g)
  return T,margin(score(T,X),y)
 B,b=clone(z);f=np.minimum(m,.01);cross=positive&(b<=0);lost=positive&(b<f-3e-5)
 record=dict(lesson_id=lesson,weight_before=sha(W.numpy()),original_weight_after=sha(B.numpy()),original_teacher_dot=float(x@z.astype(np.float64)),original_floor_losses=[keys[i]for i in np.flatnonzero(lost)],original_crossings=[keys[i]for i in np.flatnonzero(cross)],candidate=None,status="no observed floor loss")
 if not lost.any() and not cross.any():return record
 ed=e.numpy().astype(np.float64);pred=margin(S+g*np.outer(X@z.astype(np.float64),ed),y)
 # Actual reference margins constrain all rows. Permit only tiny nominal
 # slack in the solve; independent represented clone is final authority.
 floor=np.where(positive,np.maximum(f,pred-2e-7),pred-2e-7)
 try:lo,hi=intervals(S,y,ed,g,floor,np.ones(len(y),bool))
 except ValueError as exc:record["status"]="empty source slabs";record["detail"]=str(exc);return record
 if teacher:
  TX=np.stack([v[0]for v in teacher.values()]);cols=np.array([v[1]for v in teacher.values()])
  tm=(TX*(W[:,cols].double()-W[:,50256:50257].double()).T.numpy()).sum(1);tf=np.clip(tm,0.,.05);tp=tm>0
  A=g*(ed[cols]-ed[50256])[:,None]*TX
  Q=np.vstack([X,A[tp]]);lo=np.r_[lo,(tf-tm)[tp]-2e-7];hi=np.r_[hi,np.full(tp.sum(),np.inf)]
 else:Q=X
 try:q,d=solve(x,Q,lo,hi,np.zeros_like(x))
 except ValueError as exc:record["status"]="solver refused";record["detail"]=str(exc);return record
 record["solver"]=d
 if not d["primal_valid"]:record["status"]="no numerically certified solution";return record
 q=q.astype(np.float32);T,a=clone(q)
 actual_dot=float(x@q.astype(np.float64))
 safe=bool(np.all(a>=b-3e-5)and np.all(a[positive]>=f[positive]-3e-5)and np.all(a[positive]>0)and not np.any((b>0)&(a<=0))and np.linalg.norm(q.astype(np.float64))<=np.linalg.norm(x)+1e-7)
 if teacher:
  am=(TX*(T[:,cols].double()-T[:,50256:50257].double()).T.numpy()).sum(1)
  safe=safe and bool(np.all(am[tp]>=tf[tp]-3e-5))
 else:am=np.array([])
 record["candidate"]=dict(weight_after=sha(T.numpy()),teacher_dot=actual_dot,safe=safe,source_floor_loss=int(np.sum(positive&(a<f-3e-5))),source_crossing=int(np.sum(positive&(a<=0))),source_regressions=int(np.sum(a<b-3e-5)),recovered_lost_source_margins={keys[i]:float(a[i])for i in np.flatnonzero(lost|cross)},actual_source=a.tolist(),teacher_margins=am.tolist())
 record["status"]=("strict"if actual_dot>=record["original_teacher_dot"]-1e-6 else "tradeoff")if safe else "represented refusal"
 return record
def run(path):
 diagnostic=[];H=hashlib.sha256();W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;stop=None;raw_pending=None;authority=None;latest=None;hist={};pairs={};traces={};probes={};pr={};panels={};chain=0;onsets=0;floor=0;cross=0;native_floor=0;maxdelta=0.;t=None;ever=None;teacher={};stop_observation=None;stop_count=0;eligible_total=0;stop_crossings=0
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="native_pair_credit":pairs[d["pair_id"]]=d
  elif st=="relation_native_trace":traces[d["source"]]=d
  elif st=="panel"and d["tag"]=="training_probe-2":panels[d["key"]]=d
  elif st=="probe_recovery":pr[d["source"]]=d
  elif st=="all_rival_probe":
   sid=d["source"];r=pr[sid];v=dec(d["feature"]);a=pairs[d["pair_id"]];req(v.shape==(516,)and a["lesson_id"].split("-",2)[2]==sid and a["actual"][0]["target_token_id"]==d["target"]and traces[sid]["row"]==d["row"]and traces[sid]["fact_status"]=="QUALIFIED","original acquired same source target and actual row")
   if d["kind"]=="actual_current_training_probe":
    p=panels[sid];req(r["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"and r["feature"]["sha256"]==d["feature"]["sha256"]and r["authority"] and r["acquired_pair"]==d["pair_id"]and p["ranks"][0]["score_f32_sha256"]==r["score_sha"] and r["feature_digest"]==data_sha256(torch.from_numpy(v)),"current actual source-only free feature")
   else:raise RuntimeError("actual current source probes required; historical fallback prohibited")
   probes[sid]=(d,v.astype(np.float64))
  elif st=="full_projector_chunk":
   req(d["left"]==end and d["right"]==min(end+4096,50257),"exact contiguous full source W");W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   req(anchor is None and end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W)and len(probes)==36,"exact actual prior projector and current source panel");anchor=d
   req(all(r["projector_sha"]==anchor["logical_sha"]for r in pr.values()if r["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"),"actual source probes on same current W")
  elif st=="probe_authority":
   req(authority is None and d["checks"]==3 and len(d["records"])==36 and [r["source"]for r in d["records"]]==sorted(probes),"actual current source fact bank rechecks")
   for r in d["records"]:
    q=probes[r["source"]][0];req(r["feature_sha"]==q["feature"]["sha256"]and r["row"]==q["row"]and r["kind"]==q["kind"]and isinstance(r["fact_digest"],str)and len(r["fact_digest"])>0,"same actual current source identity")
   authority=d
  elif st=="recovered_floor_guard":
   req(anchor is not None and pending is None and stop is None and raw_pending is None and d["weight_before"]==sha(W.numpy())and authority is not None and authority["lesson_id"]==d["lesson_id"]and authority["source"]==d["source"],"actual current replay gradient chain and current fact bank");pending=d;authority=None
  elif st=="margin_guard":
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");wave=int(d["lesson_id"].split("-")[0][4:])
   if wave<=6:
    if pos==0:hist[sid]=d
    continue
   req(wave==7 and anchor and raw_pending is None and latest["source"]==sid and latest["pos"]==pos and latest["eventful"],"actual current scored replay")
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);req(hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"],"actual local score")
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;req(sha(e.numpy())==d["native_error_sha"],"independent exact native CE")
   x=dec(d["feature"]).astype(np.float64);z=dec(d["projected"]);gain=d["gain"];wb=sha(W.numpy());req(wb==d["teacher_w_before"],"original teacher W before")
   keys=sorted(probes);X=np.stack([probes[k][1]for k in keys]);y=np.array([probes[k][0]["target"]for k in keys]);S=score(W,X);m=margin(S,y)
   if ever is None:ever=m<=0
   else:ever|=m<=0
   positive=ever&(m>1e-5);f=np.minimum(m,.01)
   ed=e.numpy().astype(np.float64);D=gain*np.outer(X@x,ed);native=margin(S+D,y)
   pred=margin(S+gain*np.outer(X@z.astype(np.float64),ed),y)
   if pos==0:
    g=pending;req(g and g["source"]==sid and g["lesson_id"]==d["lesson_id"] and sid in probes and g["floor"]==.01,"same actual current recovery floor")
    rr=g["records"];req([r["source"]for r in rr]==keys and sha(S)==g["score_before_sha"],"full exact actual source score digest")
    # Independent scalar all-rival cap, no import of the candidate helper.
    for i,k in enumerate(keys):
     r=rr[i];p=probes[k][0];req(r["feature_sha"]==p["feature"]["sha256"]and r["target"]==p["target"]and r["row"]==p["row"]and r["eligible"]==bool(positive[i])and r["ever_nonpositive"]==bool(ever[i]),"prior actual source chronology and identity")
     for name,v in (("before",m[i]),("floor",f[i]),("native",native[i]),("predicted",pred[i])):req(abs(r[name]-float(v))<1e-10,"independent actual full-vocabulary margin")
    cap=independent_cap(S,D,y,positive,.01)
    req(abs(g["alpha"]-cap)<1e-12 and np.array_equal((torch.from_numpy(x.astype(np.float32))*cap).numpy(),z),"independent exact represented recovery cap")
    req(np.all(pred[positive]>=f[positive]-3e-7)and np.all(pred[positive]>0),"represented recovered source floor")
    teacher[sid]=(x.copy(),d["target"]);eligible_total+=int(positive.sum())
   else:
    # Preserve the original teacher conditional STOP constraints; the
    # actual source full-vocabulary chronology is observed, not enforced.
    records=d["records"];req([r["source"]for r in records]==list(teacher),"original ordered teacher witness bank")
    if records:
     TX=torch.from_numpy(np.stack([v[0]for v in teacher.values()]));cols=[v[1]for v in teacher.values()]
     tm=(TX*(W[:,cols].double()-W[:,50256:50257].double()).T).sum(1)
     tf=tm.clamp(min=0.,max=.05);tp=tm>0
     A=gain*(e[cols].double()-e[50256].double())[:,None]*TX
     pm=tm+A@torch.from_numpy(z.astype(np.float64));nm=tm+A@torch.from_numpy(x)
     req(np.linalg.norm(z.astype(np.float64))<=np.linalg.norm(x)+1e-6 and bool((pm[tp]>=tf[tp]-2e-6).all()),"bounded original conditional STOP floor")
     for i,r in enumerate(records):
      k=r["source"];req(r["target"]==cols[i]and r["feature_sha"]==sha(teacher[k][0].astype(np.float32))and r["eligible"]==bool(tp[i]),"original teacher witness identity")
      for field,v in (("before",tm[i]),("floor",tf[i]),("native",nm[i]),("predicted",pm[i])):req(abs(float(v)-r[field])<1e-8,"original conditional STOP margins")
    else:req(np.array_equal(z,x.astype(np.float32)),"unchanged STOP with no witness")
    diagnostic.append(stop_probe(W,X,y,S,m,x,z,e,gain,positive,teacher,keys,d["lesson_id"]))
   zt=torch.from_numpy(z);tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(zt[lo:lo+tile],e),alpha=gain)
   after=sha(W.numpy());raw_pending=(d["lesson_id"],d["role"],wb,after);chain+=1
   A=score(W,X);a=margin(A,y);delta=float(np.max(np.abs(a-pred)))
   if pos==0:
    req(after==g["weight_after"]and sha(A)==g["score_after_sha"]and np.max(np.abs(a-[r["after"]for r in rr]))<1e-10,"exact recovered actual full W and source score")
    loss=int(np.sum((a<f-3e-5)&positive));crossings=int(np.sum((a<=0)&positive));req(loss==crossings==0 and delta<3e-5 and abs(delta-g["rounding_delta"])<1e-10,"actual earned-recovery floor")
    floor+=loss;cross+=crossings;native_floor+=int(np.sum((native<f-3e-5)&positive));maxdelta=max(maxdelta,delta);onsets+=1;pending=None;ever|=a<=0
   else:
    if records:
     am=(TX*(W[:,cols].double()-W[:,50256:50257].double()).T).sum(1)
     req(bool((am[tp]>=tf[tp]-3e-5).all()) and all(abs(float(v)-r["after"])<1e-8 for v,r in zip(am,records)),"original teacher STOP rounded margins")
    stop=(d["lesson_id"],wb,after)
    ever|=a<=0;stop_crossings+=int(np.sum(positive&(a<=0)))
    stop_observation=(d["lesson_id"],sid,wb,after,sha(S),sha(A),ever.copy(),m,a)
  elif st=="projector_chain":req(stop==(d["lesson_id"],d["before"],d["after"]) and d["role"]=="STOP","actual original STOP chain");stop=None
  elif st=="recovery_observation":
   req(stop is None and stop_observation is not None,"actual STOP observation follows original chain")
   lesson,sid,wb,wa,bs,as_,eh,mb,ma=stop_observation
   req((d["lesson_id"],d["source"],d["weight_before"],d["weight_after"],d["before_sha"],d["after_sha"])==(lesson,sid,wb,wa,bs,as_) and d["role"]=="STOP"and d["authority_checks"]==2,"exact same before-after current source STOP")
   req(np.array_equal(d["ever_nonpositive"],eh)and np.max(np.abs(mb-d["margins_before"]))<1e-10 and np.max(np.abs(ma-d["margins_after"]))<1e-10,"exact chronological STOP source scores")
   req([r["source"]for r in d["authority_records"]]==sorted(probes),"complete observed current STOP source authority")
   for r in d["authority_records"]:
    q=probes[r["source"]][0];req(r["feature_sha"]==q["feature"]["sha256"]and r["row"]==q["row"]and r["kind"]==q["kind"]and isinstance(r["fact_digest"],str)and len(r["fact_digest"])>0,"same actual current STOP source identity")
   stop_count+=1;stop_observation=None
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:req(stop_observation is None and raw_pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]),"exact native scored write receipt");raw_pending=None
   else:req(raw_pending is None and r["w_before"]==r["w_after"]==sha(W.numpy()),"actual eventless no W mutation")
  elif st=="dose_padding":req(anchor is not None and pending is None and stop is None and raw_pending is None and authority is None and d["projector_sha"]==data_sha256(W),"independent exact final W including sensory padding")
  elif st=="terminal":t=d
 req(t and t["status"]=="COMPLETE"and anchor and len(probes)==36 and pending is None and stop is None and raw_pending is None and authority is None and stop_observation is None and chain==onsets+stop_count and onsets>0,"complete actual read-aligned native chain")
 return dict(status="INDEPENDENT_Y195_RECOVERED_CHAIN_PASS",arm=t["arm"],seed=t["seed"],raw_sha256=H.hexdigest(),chain_updates=chain,guarded_ONSET=onsets,native_predicted_floor_losses=native_floor,actual_floor_losses=floor,actual_positive_margin_crossings=cross,rounding_max_delta=maxdelta,current_actual_read_probes=sum(p[0]["kind"]=="actual_current_training_probe"for p in probes.values()),observed_STOP=stop_count,eligible_recovered_source_rows=eligible_total,observed_STOP_recovered_crossings=stop_crossings,execution_permitted=False,diagnostic=diagnostic)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print({k:v for k,v in r.items()if k!="diagnostic"})
if __name__=="__main__":main()
