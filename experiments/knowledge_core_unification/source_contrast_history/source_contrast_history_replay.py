"""Detached replay of actual recorded Y08 source/read/writer receipts.
No Flat/native owner instantiated, no native write executed, no teacher target
or score enters SourceHistory. Local replay receipts are re-bound to original
verified raw source bytes, not portable/live source authority.
"""
import argparse,json,hashlib
from collections import Counter
import torch
from pilot_scope import LiteralOccurrence,Registry
from source_contrast_history_reference import SourceHistory,CompletedWriter,digest
from absent_answer_axis_audit import PINS,PIN_NATIVE,req,vec
class ReplayOwner:pass
def run(name,path):
 h=hashlib.sha256();start=None;writers={};guards=[];terminal=None
 with open(path,"rb")as f:
  for line in f:
   h.update(line);x=json.loads(line)
   if x["stage"]=="start":start=x
   elif x["stage"]=="writer":
    r=x["receipt"];key=(r["lesson_id"],r["position"]);req(key not in writers,"actual writer unique");writers[key]=r
   elif x["stage"]=="margin_guard"and x["role"]=="ONSET":guards.append(x)
   elif x["stage"]=="terminal":terminal=x
 req(h.hexdigest()==PINS[name]and start["source"]==PIN_NATIVE and terminal["status"]=="COMPLETE"and len(writers)==144,"actual exact completed source proof")
 req({g["lesson_id"]for g in guards}=={k for(k,p),r in writers.items()if p==0 and r["scored"]},"exact scored onset inventory")
 reg=Registry();receipts={}
 for d in start["source_declaration"]:
  if d["split"]!="train":continue
  raw=d["prompt"].encode();req(hashlib.sha256(raw).hexdigest()==d["raw_sha256"],"exact source raw")
  rr=[]
  for key,cls in (("cue","person"),("context","place")):
   s=d[key];r=LiteralOccurrence(d["address"][0],d["source_id"],d["revision"],d["source_id"]+":"+s["role"]+":"+str(s["start"]),raw,s["start"],s["end"],s["role"],cls,s["literal"]);reg.add(r);rr.append(r)
  receipts[d["source_id"]]=tuple(rr)
 o=ReplayOwner();scope=SourceHistory(o,reg,0,capacity=32,max_events=4096);counts=Counter();rows=[]
 for g in guards:
  w=writers[g["lesson_id"],0];sid=g["lesson_id"].split("-",2)[2]
  req(w["scored"]and w["ticks"]==g["ticks"]and w["w_before"]==g["teacher_w_before"],"actual original observed writer join")
  x=torch.from_numpy(vec(g["feature"],516));a,b=receipts[sid];r=scope.begin(o,0,a,b,x,tuple(g["ticks"]),g["lesson_id"],eventful=True,position=0)
  req(r.feature_sha256==g["feature"]["sha256"],"actual original raw read bytes")
  row=dict(source=sid,event=g["lesson_id"],tick=r.tick,key=a.key,context=b.identity,feature_sha256=r.feature_sha256,proposals={})
  for mode in ("contrast","sham","same_context"):
   p=scope.propose(o,0,r,mode)
   if p is None:counts[mode+":refused"]+=1;row["proposals"][mode]=dict(status=scope.last_reason);continue
   req(scope.valid(o,0,r,p)and not p.authority and not p.execution_permitted and a.role=="giver","actual bounded forward source contrast only")
   counts[mode+":proposed"]+=1;row["proposals"][mode]=dict(status="CANDIDATE_ONLY",prior_event=p.prior_event,prior_tick=p.prior_tick,direction_sha256=digest(p.direction),dose=p.dose)
  scope.commit(o,0,r,CompletedWriter(r.event_ref,0,r.tick,r.feature_sha256));rows.append(row)
 req(scope.counts()["pending"]is False and scope.counts()["seen"]==len(guards),"bounded causal replay")
 out=dict(name=name,actual_scored_onsets=len(guards),counts=dict(counts),history_counts=scope.counts(),rows=rows,execution_permitted=False)
 scope.close();return out
if __name__=="__main__":
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 a=argparse.ArgumentParser();a.add_argument("name");a.add_argument("path");z=a.parse_args();print(json.dumps(run(z.name,z.path),sort_keys=True,separators=(",",":"),allow_nan=False))
