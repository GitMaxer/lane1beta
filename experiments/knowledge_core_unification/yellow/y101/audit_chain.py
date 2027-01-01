"""Independent actual current-source read alignment, full W and native credit."""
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
def run(path):
 H=hashlib.sha256();W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;stop=None;raw_pending=None;authority=None;latest=None;hist={};pairs={};traces={};probes={};pr={};panels={};chain=0;onsets=0;floor=0;cross=0;native_floor=0;original_floor=0;maxdelta=0.;mix={};fallback=0;t=None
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
   else:req(d["kind"]=="historical_scored_ONSET"and r["status"]=="UNAVAILABLE_ACTUAL_ONSET"and hist[sid]["feature"]["sha256"]==d["feature"]["sha256"],"explicit historical scored fallback only")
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
  elif st=="all_rival_guard":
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
   if pos==0:
    g=pending;req(g and g["source"]==sid and g["lesson_id"]==d["lesson_id"] and sid in probes,"same actual current read alignment")
    keys=sorted(set(probes)-{sid});rr=g["records"];req([r["source"]for r in rr]==keys,"all other original sources")
    X=np.stack([probes[k][1]for k in keys]);y=np.array([probes[k][0]["target"]for k in keys]);S=score(W,X);m=margin(S,y);f0=np.clip(m,0.,.05);f=np.clip(m,0.,g["floor_value"]);positive=m>0
    req(g["floor_value"]==(.01 if probes[sid][0]["kind"]=="actual_current_training_probe" else .05),"fixed prospective survival tolerance")
    req(sha(S)==g["score_before_sha"]and np.max(np.abs(m-[r["before"]for r in rr]))<1e-10,"exact current full-vocab scores and margins")
    native=margin(S+gain*np.outer(X@x,e.numpy().astype(np.float64)),y);pred=margin(S+gain*np.outer(X@z.astype(np.float64),e.numpy().astype(np.float64)),y)
    req(np.max(np.abs(native-[r["stock"]for r in rr]))<1e-10 and np.max(np.abs(pred-[r["predicted"]for r in rr]))<1e-10,"independent actual full-vocab predicted margin")
    for i,k in enumerate(keys):
     r=rr[i];p=probes[k][0];req(r["feature_sha"]==p["feature"]["sha256"]and r["target"]==p["target"]and r["row"]==p["row"]and r["eligible"]==bool(positive[i])and abs(r["floor"]-f[i])<1e-10 and abs(r["original_floor"]-f0[i])<1e-10,"prior actual source probe identity and floor")
    q=probes[sid][1];own=probes[sid][0];req(g["current_source_read_kind"]==own["kind"]and g["current_source_read_sha"]==own["feature"]["sha256"],"same source read alignment no inference target")
    req(np.linalg.norm(z.astype(np.float64))<=np.linalg.norm(x)+2e-6 and abs(float(x@z.astype(np.float64))-g["actual_current_dot"])<1e-10 and abs(float(q@z.astype(np.float64))-g["actual_read_dot"])<1e-10,"actual bounded direction dot")
    tm=g["trust_math"];am=g["alignment_math"]
    req(g["policy"]=="relaxed" and g["actual_current_dot"]>=am["strict_teacher_dot"]-2e-5 and g["actual_read_dot"]>=am["strict_read_dot"]-2e-5 and abs(g["actual_current_dot"]-am["chosen_teacher_dot"])<2e-5 and abs(g["actual_read_dot"]-am["chosen_read_dot"])<2e-5,"actual chosen relaxed teacher/read progress")
    if own["kind"]!="actual_current_training_probe":req(am["fallback"]=="actual_current_probe_unavailable","explicit unavailable own probe fallback");fallback+=1
    else:
     req(am["fallback"] is None,"actual current read no historical substitution")
     # Independently re-evaluate strict reference and full relaxed floor
     # from the real current W, not claimed prior solver metadata.
     from slab import intervals
     from align import choose
     lo,hi,_,_=intervals(S,y,e.numpy().astype(np.float64),gain,.05)
     strict,_,_=choose(x,q,X,lo,hi)
     req(abs(float(x@strict)-am["strict_teacher_dot"])<1e-8 and abs(float(q@strict)-am["strict_read_dot"])<1e-8,"reconstructed strict progress reference")
     mix[str(am["selected"])]=mix.get(str(am["selected"]),0)+1
    req(np.all(pred[positive]>=f[positive]-2e-5),"independent protected all other predicted margin floor")
   zt=torch.from_numpy(z);tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(zt[lo:lo+tile],e),alpha=gain)
   after=sha(W.numpy());raw_pending=(d["lesson_id"],d["role"],wb,after);chain+=1
   if pos==0:
    req(after==g["weight_after"],"exact actual replay W update chain");A=score(W,X);a=margin(A,y);req(sha(A)==g["score_after_sha"]and np.max(np.abs(a-[r["after"]for r in rr]))<1e-10,"independent actual full-vocab after scores")
    loss=int(np.sum((a<f-3e-5)&positive));crossings=int(np.sum((a<=0)&positive));req(loss==g["active_floor_losses"]and crossings==g["positive_margin_crossings"],"actual rounded full margin census")
    req(loss==0 and crossings==0,"actual independent represented survival floor")
    orig=int(np.sum((a<f0-3e-5)&positive));req(orig==g["original_floor_losses"],"independent original floor losses");original_floor+=orig
    floor+=loss;cross+=crossings;native_floor+=int(np.sum((native<f-3e-5)&positive));maxdelta=max(maxdelta,float(np.max(np.abs(a-pred))));onsets+=1;pending=None
   else:stop=(d["lesson_id"],wb,after)
  elif st=="projector_chain":req(stop==(d["lesson_id"],d["before"],d["after"]) and d["role"]=="STOP","actual original STOP chain");stop=None
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:req(raw_pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]),"exact native scored write receipt");raw_pending=None
   else:req(raw_pending is None and r["w_before"]==r["w_after"]==sha(W.numpy()),"actual eventless no W mutation")
  elif st=="terminal":t=d
 req(t and t["status"]=="COMPLETE"and anchor and len(probes)==36 and pending is None and stop is None and raw_pending is None and authority is None and chain>0 and onsets>0,"complete actual read-aligned native chain")
 return dict(status="INDEPENDENT_Y101_RELAXED_READ_CHAIN_PASS",arm=t["arm"],seed=t["seed"],raw_sha256=H.hexdigest(),chain_updates=chain,guarded_ONSET=onsets,native_predicted_floor_losses=native_floor,actual_floor_losses=floor,original_floor_losses=original_floor,actual_positive_margin_crossings=cross,rounding_max_delta=maxdelta,current_actual_read_probes=sum(p[0]["kind"]=="actual_current_training_probe"for p in probes.values()),own_read_fallback=fallback,chosen_mix_counts=mix,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r)
if __name__=="__main__":main()
