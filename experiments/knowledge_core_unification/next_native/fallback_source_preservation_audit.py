#!/usr/bin/env python3
"""Independent raw fallback-preservation read-only audit."""
import base64,collections,hashlib,json,math,struct,sys
from pathlib import Path
def req(v,m):
 if not v:raise RuntimeError(m)
def h(x):return None if x is None else x["sha256"]
def verify(x):
 if isinstance(x,dict):
  if set(x)=={"shape","dtype","sha256","b64"}:
   b=base64.b64decode(x["b64"],validate=True)
   item={"float32":4,"float64":8,"int64":8,"int32":4,"int16":2,"int8":1,"uint8":1,"bool":1}[x["dtype"]]
   req(hashlib.sha256(b).hexdigest()==x["sha256"]and len(b)==math.prod(x["shape"])*item,"tensor raw bytes")
  else:
   for y in x.values():verify(y)
 elif isinstance(x,(list,tuple)):
  for y in x:verify(y)
def one(r,k):j=[e for e in r["events"]if e["stage"]==k];req(len(j)==1,k);return j[0]
rows={};digest=hashlib.sha256();terminal=None
with Path(sys.argv[1]).open("rb")as f:
 for line in f:
  digest.update(line);r=json.loads(line)
  if r["stage"]=="start":start=r
  elif r["stage"]=="case":
   k=(r["mode"],r["key"]);req(k not in rows,"duplicate");rows[k]=r;req(r["owner_after"]==start["owner"],"owner drift")
   verify(r["events"]);req(sum(e["stage"]=="physical"for e in r["events"])==r["actual"]["physical_ticks"],"actual tick count")
   req(len(r["ranks"])==len(r["receipts"])==1,"one actual native decision")
   q=r["ranks"][0];b=base64.b64decode(q["score_f32_b64"],validate=True);req(len(b)==50257*4 and hashlib.sha256(b).hexdigest()==q["score_f32_sha256"],"score SHA")
   v=struct.unpack("<50257f",b);req(all(map(math.isfinite,v)),"finite scores")
   if q["eventful"]:req(max(range(len(v)),key=v.__getitem__)==q["winner"]==r["receipts"][0]["argmax"],"raw winner")
   fbe=[e for e in r["events"]if e["stage"]=="stimulus_vector"and e["caller"]==["compute_clause_attractor_poles",5582]]
   req(r["fallback_ids"]==(fbe[0]["ids"]if fbe else None),"actual fallback binding")
  elif r["stage"]=="terminal":terminal=r
req(terminal and terminal["status"]=="COMPLETE"and len(rows)==80,"terminal inventory")
unchanged=collections.Counter();changed=collections.Counter();eventful=collections.Counter();sham=collections.Counter()
for (mode,key),r in rows.items():
 eventful[mode]+=r["ranks"][0]["eventful"]
 if mode=="stock":continue
 s=rows["stock",key];req(r["prompt_ids"]==s["prompt_ids"],"source identity")
 if r["fallback_ids"]==s["fallback_ids"]:
  req(r["ranks"][0]["score_f32_sha256"]==s["ranks"][0]["score_f32_sha256"]and r["ranks"][0]["feature_sha256"]==s["ranks"][0]["feature_sha256"]and r["actual"]["decision_ids"]==s["actual"]["decision_ids"]and [v for v in r["events"]if v["stage"]!="primary_filter"]==[v for v in s["events"]if v["stage"]!="primary_filter"],"unchanged source physical parity")
  unchanged[mode]+=1
 else:changed[mode]+=1
 if mode=="sham":
  req(len(r["sham"])==(1 if r["fallback_ids"]is not None else 0),"sham source inventory")
  if r["sham"]:
   z=r["sham"][0];sham[z["eligible"]]+=1;req(r["fallback_ids"]==z["chosen"],"actual sham source")
   if z["eligible"]:
    req(len(z["chosen"])==len(z["primary"])and all(z["input_ids"][p["source_site"]]in z["chosen"]for p in z["replacements"]),"sham source slot evidence")
pairs=[("A-0-0","A-1-0"),("A-0-2","A-1-2"),("A-2-0","A-3-0"),("short-cat","short-dog"),("long-rabbit","long-lizard"),("neg-positive","neg-negative"),("punct-question","punct-exclamation"),("unicode-accent","unicode-plain"),("utf8-cat","utf8-dog"),("unsupported-tiny","unsupported-punct")]
for a,b in pairs:
 result={}
 for mode in start["modes"]:
  x,y=rows[mode,a],rows[mode,b];qx,qy=one(x,"selected_query"),one(y,"selected_query")
  result[mode]=dict(fallback_equal=x["fallback_ids"]==y["fallback_ids"],fallback=[x["fallback_ids"],y["fallback_ids"]],q_equal=h(qx["q"])==h(qy["q"]),read_equal=x["ranks"][0]["feature_sha256"]==y["ranks"][0]["feature_sha256"],score_equal=x["ranks"][0]["score_f32_sha256"]==y["ranks"][0]["score_f32_sha256"],winner_equal=x["ranks"][0].get("winner")==y["ranks"][0].get("winner"))
 print(json.dumps(dict(pair=[a,b],arms=result),sort_keys=True))
print("AUDIT PASS",digest.hexdigest(),"unchanged",dict(unchanged),"changed",dict(changed),"eventful",dict(eventful),"sham_eligible",dict(sham),"tick_sum",sum(r["actual"]["physical_ticks"]for r in rows.values()),"terminal",terminal)
