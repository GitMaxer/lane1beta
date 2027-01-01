"""Independent chronological recovery floor, actual full W and original STOP receipts."""
import argparse,base64,hashlib,json
from pathlib import Path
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
def upper_norm(x,axis=None):
 return np.nextafter(np.linalg.norm(x,axis=axis)*(1.+2048*np.finfo(np.float64).eps),np.inf)
def exact_norms(W):
 a=np.empty(W.shape[1],np.float64)
 for lo in range(0,W.shape[1],4096):a[lo:lo+4096]=upper_norm(W.numpy()[:,lo:lo+4096].astype(np.float64),axis=0)
 return a
def independent_terms(wn,z,e,g):
 u=float(np.finfo(np.float32).eps);u64=float(np.finfo(np.float64).eps);d=len(z)
 update=abs(g)*float(upper_norm(z.astype(np.float64)))*np.abs(e.astype(np.float64))
 req(np.max(wn+update)<np.finfo(np.float32).max/8,"independent finite rank-one range")
 werr=u*wn+(4*u/(1-4*u))*update+8*(1+abs(g))*float(np.finfo(np.float32).tiny)*np.sqrt(d)
 return update,werr
def independent_envelope(Wn,S,X,y,z,e,g):
 update,werr=independent_terms(Wn,z,e,g);d=len(z);u64=float(np.finfo(np.float64).eps)
 err=upper_norm(X,axis=1)[:,None]*(werr+32*d*u64/(1-d*u64)*(Wn+update+werr))[None,:]+1e-12
 P=S+g*np.outer(X@z.astype(np.float64),e.astype(np.float64));i=np.arange(len(y));gap=P[i,y,None]-P;rad=err[i,y,None]+err;gap[i,y]=np.inf
 return gap.min(1),(gap-rad).min(1),(gap+rad).min(1)
def original_write(W,z,e,g):
 zt=torch.from_numpy(z);tile=max(1,(4<<20)//(4*W.shape[1]))
 for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(zt[lo:lo+tile],e),alpha=g)
def run(path):
 H=hashlib.sha256();W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;stop=None;raw_pending=None;authority=None;latest=None;hist={};pairs={};traces={};probes={};pr={};panels={};chain=0;onsets=0;floor=0;cross=0;native_floor=0;maxdelta=0.;t=None;ever=None;teacher={};stop_observation=None;stop_count=0;eligible_total=0;stop_crossings=0;wn=None;norm_pending=None;norm_updates=0;mode_counts={};scalar_regressions=0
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
   req(anchor is None and end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W)and len(probes)==36,"exact actual prior projector and current source panel");anchor=d;wn=exact_norms(W)
   req(all(r["projector_sha"]==anchor["logical_sha"]for r in pr.values()if r["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"),"actual source probes on same current W")
  elif st=="probe_authority":
   req(authority is None and d["checks"]==3 and len(d["records"])==36 and [r["source"]for r in d["records"]]==sorted(probes),"actual current source fact bank rechecks")
   for r in d["records"]:
    q=probes[r["source"]][0];req(r["feature_sha"]==q["feature"]["sha256"]and r["row"]==q["row"]and r["kind"]==q["kind"]and isinstance(r["fact_digest"],str)and len(r["fact_digest"])>0,"same actual current source identity")
   authority=d
  elif st=="pareto_prewrite_guard":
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
    base=(torch.from_numpy(x.astype(np.float32))*cap).numpy();r=g["decision"];req(abs(g["alpha"]-cap)<1e-12 and abs(r["scalar_alpha"]-cap)<1e-12 and r["mode"]in("scalar","pareto","dual"),"independent exact scalar reference")
    sm,sl,su=independent_envelope(wn,S,X,y,base,e.numpy(),gain)
    cm,cl,cu=independent_envelope(wn,S,X,y,z,e.numpy(),gain)
    for field,v in (("scalar_margin",sm),("scalar_upper",su),("candidate_margin",cm),("candidate_lower",cl)):
     req(np.max(np.abs(np.asarray(r[field])-v))<1e-10,"independent pre-write numerical envelope")
    bt=float(x@base.astype(np.float64));td=float(x@z.astype(np.float64))
    req(np.linalg.norm(z.astype(np.float64))<=np.linalg.norm(x)+1e-7 and td>=bt-1e-10 and abs(r["teacher_dot"]-td)<1e-10 and abs(r["scalar_dot"]-bt)<1e-10,"independent bounded teacher progress")
    req(np.all(cl[positive]>=f[positive]-3e-5)and np.all(cl[positive]>0)and (r["mode"]=="scalar" or (td>bt+1e-8 and np.all(cl>=su-3e-5))),"independent protected pre-write certificate")
    if r["mode"]=="scalar":req(np.array_equal(base,z),"exact scalar fallback")
    # Independent actual scalar clone, not a held-label optimization.
    WC=W.clone();original_write(WC,base,e,gain);scalar_actual=margin(score(WC,X),y);del WC
    req(np.all(scalar_actual<=su+1e-10),"original scalar clone upper envelope")
    mode_counts[r["mode"]]=mode_counts.get(r["mode"],0)+1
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
   update,werr=independent_terms(wn,z,e.numpy(),gain);wn=np.nextafter((wn+update+werr)*(1.+16*np.finfo(np.float64).eps),np.inf)
   original_write(W,z,e,gain)
   req(np.all(exact_norms(W)<=wn),"actual every column inside independent norm tracker")
   after=sha(W.numpy());req(norm_pending is None,"each native write has one norm tracker")
   norm_pending=(d["lesson_id"],d["role"],wb,after,sha(z),sha(e.numpy()),float(gain),sha(wn));raw_pending=(d["lesson_id"],d["role"],wb,after);chain+=1
   A=score(W,X);a=margin(A,y);delta=float(np.max(np.abs(a-pred)))
   if pos==0:
    req(after==g["weight_after"]and sha(A)==g["score_after_sha"]and np.max(np.abs(a-[r["after"]for r in rr]))<1e-10,"exact recovered actual full W and source score")
    req(np.all(a>=cl-1e-10)and np.all(a>=scalar_actual-3e-5),"actual independent clone and envelope Pareto floor")
    scalar_regressions+=int(np.sum(a<scalar_actual-3e-5))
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
  elif st=="norm_tracker":
   req(norm_pending==(d["lesson_id"],d["role"],d["weight_before"],d["weight_after"],d["feature_sha"],d["error_sha"],d["gain"],d["upper_sha"]),"actual exact independently tracked norm update")
   norm_pending=None;norm_updates+=1
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:req(norm_pending is None and stop_observation is None and raw_pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]),"exact native scored write receipt");raw_pending=None
   else:req(raw_pending is None and r["w_before"]==r["w_after"]==sha(W.numpy()),"actual eventless no W mutation")
  elif st=="dose_padding":req(anchor is not None and pending is None and stop is None and raw_pending is None and authority is None and d["projector_sha"]==data_sha256(W),"independent exact final W including sensory padding")
  elif st=="terminal":t=d
 req(t and t["status"]=="COMPLETE"and anchor and len(probes)==36 and pending is None and stop is None and raw_pending is None and authority is None and stop_observation is None and norm_pending is None and norm_updates==chain and chain==onsets+stop_count and onsets>0,"complete actual read-aligned native chain")
 return dict(status="INDEPENDENT_Y216_RECOVERED_CHAIN_PASS",arm=t["arm"],seed=t["seed"],raw_sha256=H.hexdigest(),chain_updates=chain,guarded_ONSET=onsets,native_predicted_floor_losses=native_floor,actual_floor_losses=floor,actual_positive_margin_crossings=cross,rounding_max_delta=maxdelta,current_actual_read_probes=sum(p[0]["kind"]=="actual_current_training_probe"for p in probes.values()),observed_STOP=stop_count,eligible_recovered_source_rows=eligible_total,observed_STOP_recovered_crossings=stop_crossings,actual_scalar_regressions=scalar_regressions,norm_updates=norm_updates,mode_counts=mode_counts,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r)
if __name__=="__main__":main()
