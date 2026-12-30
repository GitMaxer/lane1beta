"""Independent actual current-source read alignment, full W and native credit."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
import margin_guard as mg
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
def anchor_rows(probes,prior,exclude=None):
 keys=sorted(set(probes)-({exclude}if exclude is not None else set()))
 return [(a,k,bank[k])for a,bank in ((("prior",prior),("current",probes))if prior is not None else (("single",probes),))for k in keys]
def audit_authority(d,probes,prior):
 req(d["checks"]==3 and len(d["records"])==36 and [r["source"]for r in d["records"]]==sorted(probes),"actual current source fact bank rechecks")
 for r in d["records"]:
  q=probes[r["source"]][0];req(r["feature_sha"]==q["feature"]["sha256"]and r["row"]==q["row"]and r["kind"]==q["kind"]and isinstance(r["fact_digest"],str)and len(r["fact_digest"])>0,"same actual current source identity")
 if prior is not None:
  records=d["prior_records"];req(len(records)==36 and [r["source"]for r in records]==sorted(prior),"actual original witness bank rechecks")
  for a,b in zip(records,d["records"]):
   q=prior[a["source"]][0];req(a["feature_sha"]==q["feature"]["sha256"]and a["kind"]==q["kind"]and a["row"]==q["row"]and all(a[k]==b[k]for k in ("source","row","fact_digest","fact_epoch","fact_source_epoch","query_source_epoch","kind")),"one exact source fact with two observed witnesses")
 else:req("prior_records"not in d,"no extra witness before midpoint")
def run(path):
 H=hashlib.sha256();W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;stop=None;raw_pending=None;authority=None;stop_authority=None;stop_guard=None;replay_bank={};stop_losses=stop_cross=stop_strict=stop_count=0;latest=None;hist={};pairs={};traces={};probes={};mid={};mid_anchor=None;prior_probes=None;dual_counts={"ONSET":0,"STOP":0};both_positive=0;both_retained=0;pr={};panels={};chain=0;onsets=0;floor=0;cross=0;native_floor=0;maxdelta=0.;mix={};fallback=0;t=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="native_pair_credit":pairs[d["pair_id"]]=d
  elif st=="relation_native_trace":traces[d["source"]]=d
  elif st=="panel"and d["tag"]in ("training_probe-2","training_probe-3"):panels[d["key"]]=d
  elif st=="probe_recovery":pr[d["source"]]=d
  elif st=="all_rival_probe":
   sid=d["source"];r=pr[sid];v=dec(d["feature"]);a=pairs[d["pair_id"]];req(v.shape==(516,)and a["lesson_id"].split("-",2)[2]==sid and a["actual"][0]["target_token_id"]==d["target"]and traces[sid]["row"]==d["row"]and traces[sid]["fact_status"]=="QUALIFIED","original acquired same source target and actual row")
   if d["kind"]=="actual_current_training_probe":
    p=panels[sid];req(r["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"and r["feature"]["sha256"]==d["feature"]["sha256"]and r["authority"] and r["acquired_pair"]==d["pair_id"]and p["ranks"][0]["score_f32_sha256"]==r["score_sha"] and r["feature_digest"]==data_sha256(torch.from_numpy(v)),"current actual source-only free feature")
   else:req(d["kind"]=="historical_scored_ONSET"and r["status"]=="UNAVAILABLE_ACTUAL_ONSET"and hist[sid]["feature"]["sha256"]==d["feature"]["sha256"],"explicit historical scored fallback only")
   probes[sid]=(d,v.astype(np.float64))
  elif st=="midpoint_probe":
   sid=d["source"];r=pr[sid];v=dec(d["feature"]);a=pairs[d["pair_id"]]
   req(sid not in mid and d["phase"]==3 and d["kind"]=="actual_current_training_probe"and r["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"and r["authority"] and r["acquired_pair"]==d["pair_id"]and r["projector_sha"]==data_sha256(W)and a["lesson_id"].split("-",2)[2]==sid and a["actual"][0]["target_token_id"]==d["target"]and traces[sid]["row"]==d["row"]and traces[sid]["fact_status"]=="QUALIFIED","actual midpoint current source-only native read")
   req(r["feature"]["sha256"]==d["feature"]["sha256"]and panels[sid]["tag"]=="training_probe-3"and panels[sid]["ranks"][0]["score_f32_sha256"]==r["score_sha"]and r["feature_digest"]==data_sha256(torch.from_numpy(v)),"exact midpoint read feature join")
   mid[sid]=(d,v.astype(np.float64))
  elif st=="midpoint_refresh":
   req(mid_anchor is None and anchor is not None and pending is None and stop is None and raw_pending is None and authority is None and stop_authority is None and stop_guard is None and d["clock"]==1140 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W)and len(mid)==len(probes)==36 and set(mid)==set(probes),"exact actual midpoint anchor and source inventory")
   old={k:probes[k][0]["feature"]["sha256"]for k in sorted(probes)};observed={k:mid[k][0]["feature"]["sha256"]for k in sorted(mid)}
   req(d["prior_features"]==old and d["observed_features"]==observed and d["eval_ticks"]==sum(pr[k]["physical_eval_ticks"]for k in mid)and d["arm"]=="split_dual","actual midpoint observations and matched read dose")
   req(d["active_features"]==observed and d["dual_prior_features"]==old,"explicit two actually observed feature anchors")
   for k in sorted(mid):
    req(all(probes[k][0][z]==mid[k][0][z]for z in ("source","target","row","pair_id","kind"))and mid[k][0]["kind"]=="actual_current_training_probe","original and current actual witness same source")
   prior_probes=probes.copy();probes=mid.copy()
   mid_anchor=d
  elif st=="full_projector_chunk":
   req(d["left"]==end and d["right"]==min(end+4096,50257),"exact contiguous full source W");W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   req(anchor is None and end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W)and len(probes)==36,"exact actual prior projector and current source panel");anchor=d
   req(all(r["projector_sha"]==anchor["logical_sha"]for r in pr.values()if r["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"),"actual source probes on same current W")
  elif st=="probe_authority":
   req(authority is None,"single actual ONSET authority")
   audit_authority(d,probes,prior_probes);authority=d
  elif st=="probe_authority_stop":
   req(stop_authority is None and probes[d["source"]][0]["target"]==d["acquired_target"],"single actual STOP authority")
   audit_authority(d,probes,prior_probes);stop_authority=d
  elif st=="all_rival_stop_guard":
   req(stop_guard is None and stop_authority is not None and stop_authority["lesson_id"]==d["lesson_id"]and stop_authority["source"]==d["source"]and d["weight_before"]==sha(W.numpy()),"actual STOP source bank and W chain")
   stop_guard=d;stop_authority=None
  elif st=="all_rival_guard":
   req(anchor is not None and pending is None and stop is None and raw_pending is None and d["weight_before"]==sha(W.numpy())and authority is not None and authority["lesson_id"]==d["lesson_id"]and authority["source"]==d["source"],"actual current replay gradient chain and current fact bank");pending=d;authority=None
  elif st=="margin_guard":
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");wave=int(d["lesson_id"].split("-")[0][4:])
   if wave<=6:
    if pos==0:hist[sid]=d
    continue
   req(wave in (7,8) and (wave==7 or mid_anchor is not None) and anchor and raw_pending is None and latest["source"]==sid and latest["pos"]==pos and latest["eventful"],"actual current scored replay")
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);req(hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"],"actual local score")
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;req(sha(e.numpy())==d["native_error_sha"],"independent exact native CE")
   x=dec(d["feature"]).astype(np.float64);z=dec(d["projected"]);gain=d["gain"];wb=sha(W.numpy());req(wb==d["teacher_w_before"],"original teacher W before")
   if pos==0:
    replay_bank[sid]=(torch.from_numpy(x.astype(np.float32)),d["target"])
    g=pending;req(g and g["source"]==sid and g["lesson_id"]==d["lesson_id"] and sid in probes,"same actual current read alignment")
    refs=anchor_rows(probes,prior_probes,sid);rr=g["records"];req([(r.get("anchor","single"),r["source"])for r in rr]==[(a,k)for a,k,p in refs],"all other actual source witnesses")
    X=np.stack([p[1]for a,k,p in refs]);y=np.array([p[0]["target"]for a,k,p in refs]);S=score(W,X);m=margin(S,y);f=np.clip(m,0.,.05);positive=m>0
    req(sha(S)==g["score_before_sha"]and np.max(np.abs(m-[r["before"]for r in rr]))<1e-10,"exact current full-vocab scores and margins")
    native=margin(S+gain*np.outer(X@x,e.numpy().astype(np.float64)),y);pred=margin(S+gain*np.outer(X@z.astype(np.float64),e.numpy().astype(np.float64)),y)
    req(np.max(np.abs(native-[r["stock"]for r in rr]))<1e-10 and np.max(np.abs(pred-[r["predicted"]for r in rr]))<1e-10,"independent actual full-vocab predicted margin")
    for i,(anchor_name,k,witness)in enumerate(refs):
     r=rr[i];p=witness[0];req(r["feature_sha"]==p["feature"]["sha256"]and r["target"]==p["target"]and r["row"]==p["row"]and r["eligible"]==bool(positive[i]),"prior actual source probe identity")
    q=probes[sid][1];own=probes[sid][0];req(g["current_source_read_kind"]==own["kind"]and g["current_source_read_sha"]==own["feature"]["sha256"],"same source read alignment no inference target")
    req(np.linalg.norm(z.astype(np.float64))<=np.linalg.norm(x)+2e-6 and abs(float(x@z.astype(np.float64))-g["actual_current_dot"])<1e-10 and abs(float(q@z.astype(np.float64))-g["actual_read_dot"])<1e-10,"actual bounded direction dot")
    tm=g["trust_math"];am=g["alignment_math"]
    if g["policy"]=="stock":req(np.array_equal(x.astype(np.float32),z),"unchanged original local direction")
    elif g["policy"]=="teacher_trust":req(abs(g["actual_current_dot"]-tm["best_dot"])<2e-5,"actual teacher trust")
    else:
     req(g["policy"]=="read_aligned"and g["actual_current_dot"]>=.9*am["base_teacher_dot"]-2e-5 and abs(g["actual_current_dot"]-am["chosen_teacher_dot"])<2e-5 and abs(g["actual_read_dot"]-am["chosen_read_dot"])<2e-5 and g["actual_read_dot"]>=am["base_read_dot"]-2e-5,"actual read/teacher progress")
     if own["kind"]!="actual_current_training_probe":req(am["fallback"]=="actual_current_probe_unavailable","explicit unavailable own probe fallback");fallback+=1
     mix[str(am["chosen_mix"])]=mix.get(str(am["chosen_mix"]),0)+1
    if g["policy"]!="stock":req(np.all(pred[positive]>=f[positive]-2e-5),"independent protected all other predicted margin floor")
   else:
    g=stop_guard;req(g and g["source"]==sid and g["lesson_id"]==d["lesson_id"] and d["target"]==50256,"actual STOP current source guard")
    refs=anchor_rows(probes,prior_probes);Q=np.stack([p[1]for a,k,p in refs]);yy=np.array([p[0]["target"]for a,k,p in refs]);Sstop=score(W,Q);mb=margin(Sstop,yy);fb=np.clip(mb,0.,.01);fs=np.clip(mb,0.,.05);pb=mb>0
    req(sha(Sstop)==g["score_before_sha"]and [(r.get("anchor","single"),r["source"])for r in g["records"]]==[(a,k)for a,k,p in refs],"actual STOP full-vocab current scores")
    req(np.max(np.abs(mb-[r["before"]for r in g["records"]]))<1e-10,"exact STOP before margins")
    prev=list(replay_bank.items());req([r["source"]for r in d["records"]]==[k for k,_ in prev],"actual original STOP bank")
    if prev:
     oldX=torch.stack([r[0]for k,r in prev]).double();cols=[r[1]for k,r in prev]
     old=(oldX*(W[:,cols].double()-W[:,50256:50257].double()).T).sum(1);oldf=old.clamp(min=0.,max=.05);oldpos=old>0
     oldA=(gain*(e[cols].double()-e[50256].double()))[:,None]*oldX
     orig,_=mg.project(torch.from_numpy(x.astype(np.float32)),oldA[oldpos],(oldf-old)[oldpos])
     req(np.max(np.abs(old.numpy()-[r["before"]for r in d["records"]]))<1e-10,"actual original teacher margins")
     for i,(k,r) in enumerate(prev):
      req(d["records"][i]["feature_sha"]==sha(r[0].numpy())and d["records"][i]["target"]==r[1],"actual original STOP teacher feature identity")
    else:orig=torch.from_numpy(x.astype(np.float32))
    req(np.array_equal(orig.numpy(),dec(g["original_direction"]))and np.linalg.norm(z.astype(np.float64))<=float(orig.double().norm())+2e-6,"exact original represented STOP radius")
    nstop=margin(Sstop+gain*np.outer(Q@orig.double().numpy(),e.numpy().astype(np.float64)),yy)
    pstop=margin(Sstop+gain*np.outer(Q@z.astype(np.float64),e.numpy().astype(np.float64)),yy)
    req(np.max(np.abs(nstop-[r["original"]for r in g["records"]]))<1e-10 and np.max(np.abs(pstop-[r["predicted"]for r in g["records"]]))<1e-10,"independent actual STOP margin arithmetic")
    for i,(anchor_name,k,witness)in enumerate(refs):
     r=g["records"][i];p=witness[0];req(r["feature_sha"]==p["feature"]["sha256"]and r["target"]==p["target"]and r["row"]==p["row"]and r["eligible"]==bool(pb[i])and abs(r["floor"]-fb[i])<1e-10,"actual STOP source probe identity and floor")
    req(np.all(pstop[pb]>=fb[pb]-2e-5),"independent predicted STOP survival")
   zt=torch.from_numpy(z);tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(zt[lo:lo+tile],e),alpha=gain)
   after=sha(W.numpy());raw_pending=(d["lesson_id"],d["role"],wb,after);chain+=1
   if pos==0:
    req(after==g["weight_after"],"exact actual replay W update chain");A=score(W,X);a=margin(A,y);req(sha(A)==g["score_after_sha"]and np.max(np.abs(a-[r["after"]for r in rr]))<1e-10,"independent actual full-vocab after scores")
    loss=int(np.sum((a<f-3e-5)&positive));crossings=int(np.sum((a<=0)&positive));req(loss==g["active_floor_losses"]and crossings==g["positive_margin_crossings"],"actual rounded full margin census")
    if g["policy"]!="stock":req(loss==0,"actual independent represented floor")
    if prior_probes is not None:
     n=len(refs)//2;bb=positive[:n]&positive[n:]
     both_positive+=int(bb.sum());both_retained+=int(np.sum(bb&(a[:n]>=f[:n]-3e-5)&(a[n:]>=f[n:]-3e-5)&(a[:n]>0)&(a[n:]>0)))
     req(crossings==0,"actual dual ONSET crossings");dual_counts["ONSET"]+=1
    floor+=loss;cross+=crossings;native_floor+=int(np.sum((native<f-3e-5)&positive));maxdelta=max(maxdelta,float(np.max(np.abs(a-pred))));onsets+=1;pending=None
   else:
    g=stop_guard;req(after==g["weight_after"],"exact STOP actual W update")
    aa=score(W,Q);ma=margin(aa,yy)
    req(sha(aa)==g["score_after_sha"]and np.max(np.abs(ma-[r["after"]for r in g["records"]]))<1e-10,"independent actual STOP after scores")
    loss=int(np.sum(pb&(ma<fb-3e-5)));crossings=int(np.sum(pb&(ma<=0)));strict=int(np.sum(pb&(ma<fs-3e-5)))
    req(loss==g["active_floor_losses"]==0 and crossings==g["positive_margin_crossings"]==0 and strict==g["strict_floor_losses"],"actual independent STOP source survival")
    if prev:
     oa=(oldX*(W[:,cols].double()-W[:,50256:50257].double()).T).sum(1)
     req(np.max(np.abs(oa.numpy()-[r["after"]for r in d["records"]]))<1e-10 and bool((oa[oldpos]>=oldf[oldpos]-3e-5).all()),"independent original historical STOP teacher floor")
    if prior_probes is not None:
     n=len(refs)//2;bb=pb[:n]&pb[n:]
     both_positive+=int(bb.sum());both_retained+=int(np.sum(bb&(ma[:n]>=fb[:n]-3e-5)&(ma[n:]>=fb[n:]-3e-5)&(ma[:n]>0)&(ma[n:]>0)));dual_counts["STOP"]+=1
    stop_losses+=loss;stop_cross+=crossings;stop_strict+=strict;stop_count+=1;stop_guard=None
    stop=(d["lesson_id"],wb,after)
  elif st=="projector_chain":req(stop==(d["lesson_id"],d["before"],d["after"]) and d["role"]=="STOP","actual original STOP chain");stop=None
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:req(raw_pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]),"exact native scored write receipt");raw_pending=None
   else:req(raw_pending is None and r["w_before"]==r["w_after"]==sha(W.numpy()),"actual eventless no W mutation")
  elif st=="terminal":t=d
 req(t and t["status"]=="COMPLETE"and anchor and len(probes)==36 and pending is None and stop is None and raw_pending is None and authority is None and stop_authority is None and stop_guard is None and chain>0 and onsets>0 and stop_count>0 and mid_anchor is not None and prior_probes is not None and t["arm"]==mid_anchor["arm"]=="split_dual"and both_positive==both_retained and dual_counts["ONSET"]>0 and dual_counts["STOP"]>0,"complete actual split native chain")
 return dict(status="INDEPENDENT_Y127_DUAL_WITNESS_CHAIN_PASS",dual_counts=dual_counts,both_positive=both_positive,both_retained=both_retained,arm=t["arm"],seed=t["seed"],raw_sha256=H.hexdigest(),chain_updates=chain,guarded_ONSET=onsets,native_predicted_floor_losses=native_floor,midpoint_weight_sha=mid_anchor["weight_sha"],midpoint_source_eval_ticks=mid_anchor["eval_ticks"],midpoint_prior_features=mid_anchor["prior_features"],midpoint_observed_features=mid_anchor["observed_features"],midpoint_active_features=mid_anchor["active_features"],actual_floor_losses=floor,STOP_count=stop_count,STOP_floor_losses=stop_losses,STOP_crossings=stop_cross,STOP_strict_floor_losses=stop_strict,actual_positive_margin_crossings=cross,rounding_max_delta=maxdelta,current_actual_read_probes=sum(p[0]["kind"]=="actual_current_training_probe"for p in probes.values()),own_read_fallback=fallback,chosen_mix_counts=mix,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r)
if __name__=="__main__":main()
