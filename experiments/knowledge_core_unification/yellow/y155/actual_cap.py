"""Independent actual current-source read alignment, full W and native credit."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
import margin_guard as mg
from ziwago.organism.trainer_handoff import data_sha256
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y154"))
from scalar import search,full_margin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y128"))
from selected_archive import selected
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
def wanted(d):
 return d["stage"]in ("relation_token_result","native_pair_credit","relation_native_trace","probe_recovery","all_rival_probe","paired_source_probe","full_projector_chunk","projector_chain_anchor","probe_authority","all_rival_guard","terminal_dose","margin_guard","projector_chain","writer","terminal")or(d["stage"]=="panel"and d["tag"]=="training_probe-2")
def run(path,receipt,proof_path):
 rec=json.loads(receipt.read_text());proof=json.loads(proof_path.read_text())
 req(proof["status"]=="INDEPENDENT_Y136_STOP_QUARTER_CHAIN_PASS"and rec["raw_sha256"]==proof["raw_sha256"],"previous exact actual native archive chain")
 adaptive=[]
 H=hashlib.sha256();W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;stop=None;raw_pending=None;authority=None;latest=None;hist={};pairs={};traces={};probes={};pr={};panels={};stop_probes={};replay_bank={};dose_record=None;dose_records=[];chain=0;onsets=0;floor=0;cross=0;native_floor=0;maxdelta=0.;mix={};fallback=0;t=None
 for d in selected(path,receipt,wanted):
  st=d["stage"]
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
  elif st=="paired_source_probe"and d["phase"]=="pre":
   sid=d["source"];v=d["positions"]["1"];req(d["authority"]and sid in probes and probes[sid][0]["row"]==d["row"]and probes[sid][0]["target"]==d["target"][0],"actual paired source authority")
   if v["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION":
    req(v["target"]==50256 and v["prefix"]==d["target"][:1] and d["decision_ids"][:1]==v["prefix"],"actual observed conditional STOP")
    stop_probes[sid]=(dec(v["feature"]).astype(np.float64),v["feature"]["sha256"])
   else:req(v["status"]=="UNAVAILABLE_ACTUAL_SOURCE_POSITION"and v["feature"]is None,"no fictitious observed STOP")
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
  elif st=="terminal_dose":
   req(dose_record is None and anchor and d["mode"]=="uniform_quarter"and d["dose"]==.25 and d["weight_before"]==sha(W.numpy())and d["checks"]==3,"actual uniform quarter STOP before W")
   rr=d["source_authority"];req([r["source"]for r in rr]==sorted(probes),"exact actual original source authority bank")
   for r in rr:
    q=probes[r["source"]][0];req(r["feature_sha"]==q["feature"]["sha256"]and r["row"]==q["row"]and r["kind"]==q["kind"]and isinstance(r["fact_digest"],str)and r["fact_digest"],"actual source-bound pre-rehearsal field")
   dose_record=d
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
    replay_bank[sid]=(torch.from_numpy(x.astype(np.float32)),d["target"])
    g=pending;req(g and g["source"]==sid and g["lesson_id"]==d["lesson_id"] and sid in probes,"same actual current read alignment")
    keys=sorted(set(probes)-{sid});rr=g["records"];req([r["source"]for r in rr]==keys,"all other original sources")
    X=np.stack([probes[k][1]for k in keys]);y=np.array([probes[k][0]["target"]for k in keys]);S=score(W,X);m=margin(S,y);f=np.clip(m,0.,.05);positive=m>0
    req(sha(S)==g["score_before_sha"]and np.max(np.abs(m-[r["before"]for r in rr]))<1e-10,"exact current full-vocab scores and margins")
    native=margin(S+gain*np.outer(X@x,e.numpy().astype(np.float64)),y);pred=margin(S+gain*np.outer(X@z.astype(np.float64),e.numpy().astype(np.float64)),y)
    req(np.max(np.abs(native-[r["stock"]for r in rr]))<1e-10 and np.max(np.abs(pred-[r["predicted"]for r in rr]))<1e-10,"independent actual full-vocab predicted margin")
    for i,k in enumerate(keys):
     r=rr[i];p=probes[k][0];req(r["feature_sha"]==p["feature"]["sha256"]and r["target"]==p["target"]and r["row"]==p["row"]and r["eligible"]==bool(positive[i]),"prior actual source probe identity")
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
   if pos:
    g=dose_record;req(g and g["source"]==sid and g["lesson_id"]==d["lesson_id"]and d["target"]==50256,"actual STOP dose record")
    prev=list(replay_bank.items());req([r["source"]for r in d["records"]]==[k for k,_ in prev],"actual original teacher bank")
    if prev:
     oldX=torch.stack([r[0]for k,r in prev]).double();cols=[r[1]for k,r in prev];old=(oldX*(W[:,cols].double()-W[:,50256:50257].double()).T).sum(1);oldf=old.clamp(min=0.,max=.05);posold=old>0
     oldA=(gain*(e[cols].double()-e[50256].double()))[:,None]*oldX
     orig,_=mg.project(torch.from_numpy(x.astype(np.float32)),oldA[posold],(oldf-old)[posold])
     req(np.max(np.abs(old.numpy()-[r["before"]for r in d["records"]]))<1e-10,"exact original teacher margin before")
    else:orig=torch.from_numpy(x.astype(np.float32))
    req(np.array_equal(orig.numpy(),dec(g["original_direction"]))and np.array_equal((orig*.25).numpy(),z),"exact original represented STOP and quarter native direction")
    keys=sorted(probes);sk=sorted(stop_probes);refs=[("ONSET",k,probes[k][1],probes[k][0]["target"],probes[k][0]["feature"]["sha256"])for k in keys]+[("STOP",k,stop_probes[k][0],50256,stop_probes[k][1])for k in sk]
    Q=np.stack([r[2]for r in refs]);yq=np.array([r[3]for r in refs]);Sstop=score(W,Q);mb=margin(Sstop,yq);fb=np.clip(mb,0.,.05);pb=mb>0;rr=g["rows"]
    req(sha(Sstop)==g["score_before_sha"]and len(rr)==len(refs),"same actual source paired score inventory")
    for i,(role,k,_,target,h)in enumerate(refs):
     r=rr[i];req((r["role"],r["source"],r["target"],r["feature_sha"])==(role,k,target,h)and r["eligible"]==bool(pb[i])and abs(r["before"]-mb[i])<1e-10 and abs(r["floor"]-fb[i])<1e-10,"exact actual current source pair feature binding")
    origm=margin(Sstop+gain*np.outer(Q@orig.double().numpy(),e.numpy().astype(np.float64)),yq);predm=margin(Sstop+gain*np.outer(Q@z.astype(np.float64),e.numpy().astype(np.float64)),yq)
    req(np.max(np.abs(origm-[r["original"]for r in rr]))<1e-10 and np.max(np.abs(predm-[r["predicted"]for r in rr]))<1e-10,"exact original vs dose projected margin")
    B=gain*np.outer(Q@orig.double().numpy(),e.numpy().astype(np.float64))
    fit=search(Sstop,B,yq);req(np.max(np.abs(fit["base"]-mb))<1e-10 and np.max(np.abs(fit["choices"]["quarter"]["margins"]-predm))<1e-10 and np.max(np.abs(fit["choices"]["full"]["margins"]-origm))<1e-10,"scalar origin and actual projected quarter/full native receipts")
    for name,alpha in (("cap_quarter_positive",min(.25,fit["positive_cap"])),("cap_quarter_strict",min(.25,fit["strict_cap"])),("cap_max_positive",fit["positive_cap"])):
     a0=full_margin(Sstop,B,yq,alpha);gain0=float(np.logaddexp(0.,-mb).sum()-np.logaddexp(0.,-a0).sum()-4*np.maximum(fb-a0,0.)[pb].sum())
     req(np.all(a0[pb]>=np.minimum(.05 if name=="cap_quarter_strict"else .001,mb[pb])-1e-10),"represented cap preserves all current qualified positive source borders")
     fit["choices"][name]=dict(alpha=alpha,utility_gain=gain0,margins=a0,positive=int((a0>0).sum()))
    own=next((i for i,r in enumerate(refs)if r[0]=="STOP"and r[1]==sid),None)
    outcomes={}
    for mode,c0 in fit["choices"].items():
     m0=c0["margins"];floors=pb&(m0<fb-3e-5);crossings=pb&(m0<=0)
     outcomes[mode]=dict(alpha=c0["alpha"],utility_gain=c0["utility_gain"],positive=c0["positive"],ONSET_floor=int(floors[:36].sum()),ONSET_cross=int(crossings[:36].sum()),STOP_floor=int(floors[36:].sum()),STOP_cross=int(crossings[36:].sum()),own_STOP_gain=float(m0[own]-mb[own])if own is not None else None)
    adaptive.append(dict(source=sid,strict_cap=fit["strict_cap"],positive_cap=fit["positive_cap"],retained_lines=fit["retained_lines"],total_lines=fit["total_lines"],outcomes=outcomes))

   zt=torch.from_numpy(z);tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(zt[lo:lo+tile],e),alpha=gain)
   after=sha(W.numpy());raw_pending=(d["lesson_id"],d["role"],wb,after);chain+=1
   if pos==0:
    req(after==g["weight_after"],"exact actual replay W update chain");A=score(W,X);a=margin(A,y);req(sha(A)==g["score_after_sha"]and np.max(np.abs(a-[r["after"]for r in rr]))<1e-10,"independent actual full-vocab after scores")
    loss=int(np.sum((a<f-3e-5)&positive));crossings=int(np.sum((a<=0)&positive));req(loss==g["active_floor_losses"]and crossings==g["positive_margin_crossings"],"actual rounded full margin census")
    if g["policy"]!="stock":req(loss==0,"actual independent represented floor")
    floor+=loss;cross+=crossings;native_floor+=int(np.sum((native<f-3e-5)&positive));maxdelta=max(maxdelta,float(np.max(np.abs(a-pred))));onsets+=1;pending=None
   else:
    req(after==g["weight_after"],"actual native quarter STOP represented matrix");Astop=score(W,Q);ma=margin(Astop,yq)
    req(sha(Astop)==g["score_after_sha"]and np.max(np.abs(ma-[r["after"]for r in rr]))<1e-10,"actual full paired score after")
    if prev:
     oa=(oldX*(W[:,cols].double()-W[:,50256:50257].double()).T).sum(1)
     req(np.max(np.abs(oa.numpy()-[r["after"]for r in d["records"]]))<1e-10 and bool((oa[posold]>=oldf[posold]-3e-5).all()),"actual original teacher margin floor")
    dose_records.append(dict(source=sid,original_ONSET_floor_losses=int(np.sum(pb[:36]&(origm[:36]<fb[:36]-3e-5))),actual_ONSET_floor_losses=int(np.sum(pb[:36]&(ma[:36]<fb[:36]-3e-5))),original_ONSET_crossings=int(np.sum(pb[:36]&(origm[:36]<=0))),actual_ONSET_crossings=int(np.sum(pb[:36]&(ma[:36]<=0))),actual_STOP_floor_losses=int(np.sum(pb[36:]&(ma[36:]<fb[36:]-3e-5))),actual_STOP_crossings=int(np.sum(pb[36:]&(ma[36:]<=0)))))
    dose_record=None;stop=(d["lesson_id"],wb,after)
  elif st=="projector_chain":req(stop==(d["lesson_id"],d["before"],d["after"]) and d["role"]=="STOP","actual original STOP chain");stop=None
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:req(raw_pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]),"exact native scored write receipt");raw_pending=None
   else:req(raw_pending is None and r["w_before"]==r["w_after"]==sha(W.numpy()),"actual eventless no W mutation")
  elif st=="terminal":t=d
 req(t and t["status"]=="COMPLETE"and anchor and len(probes)==36 and pending is None and stop is None and raw_pending is None and authority is None and chain>0 and onsets>0 and dose_record is None and len(dose_records)>0,"complete actual quarter native chain")
 req(chain==proof["chain_updates"]and len(adaptive)==len(proof["dose_records"]),"independent exact native event count")
 return dict(status="EXACT_Y155_ACTUAL_STOP_CAPPED_QUARTER_FORECAST",adaptive=adaptive,dose_records=dose_records,actual_STOP_probes=len(stop_probes),arm=t["arm"],seed=t["seed"],raw_sha256=rec["raw_sha256"],chain_updates=chain,guarded_ONSET=onsets,native_predicted_floor_losses=native_floor,actual_floor_losses=floor,actual_positive_margin_crossings=cross,rounding_max_delta=maxdelta,current_actual_read_probes=sum(p[0]["kind"]=="actual_current_training_probe"for p in probes.values()),own_read_fallback=fallback,chosen_mix_counts=mix,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("receipt",type=Path);p.add_argument("proof",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw,a.receipt,a.proof)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r)
if __name__=="__main__":main()
