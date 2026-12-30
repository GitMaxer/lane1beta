#!/usr/bin/env python3
"""Independent raw A2917 actual native qualification auditor."""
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
digest=hashlib.sha256();stages=collections.Counter();panels={};queries={};writes={};credits={};teacher=collections.Counter();training=[];summ=[];terminal=None;anchor=None;lastbank=None;targets=collections.defaultdict(set)
with Path(sys.argv[1]).open("rb")as f:
 for line in f:
  digest.update(line);r=json.loads(line);stages[r["stage"]]+=1
  if r["stage"]=="start":
   start=r;cases={x["key"]:x for x in start["cases"]};req(start["seed"]==2917 and len(cases)==12,"fixed seed/panel")
  elif r["stage"]=="initial_anchor":
   anchor=r;req(hashlib.sha256(json.dumps(r["body"],sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()==r["sha256"],"actual initial-only anchor")
   if len(sys.argv)>2:req(r["sha256"]==sys.argv[2],"stock anchor exact")
  elif r["stage"]=="panel":
   k=(r["tag"],r["key"]);req(k not in panels,"duplicate panel");panels[k]=r;verify(r["events"])
   req(sum(e["stage"]=="physical"for e in r["events"])==r["actual"]["physical_ticks"]and len(r["ranks"])==len(r["receipts"]),"free physical count")
   target=cases[r["key"]]["response_ids"]+[50256];req(r["expected"]==target,"actual source teacher target")
   for q,w in zip(r["ranks"],r["receipts"]):
    b=base64.b64decode(q["score_f32_b64"],validate=True);req(len(b)==50257*4 and hashlib.sha256(b).hexdigest()==q["score_f32_sha256"],"actual full score SHA")
    v=struct.unpack("<50257f",b);req(all(map(math.isfinite,v)),"finite score")
    if q["eventful"]:
     req(max(range(len(v)),key=v.__getitem__)==q["winner"]==w["argmax"],"raw full-vocab winner")
     if q["target"]is not None:req(1+sum(x>v[q["target"]]for x in v)==q["rank"],"rank")
   a=r["actual"];req(r["exact"]==(a["decision_ids"]==target and a["learned_eos"]and a["eventless_decisions"]==0 and a["observed_output"].strip()==cases[r["key"]]["response"]),"genuine learned EOS")
  elif r["stage"]=="train_query":
   k=(r["wave"],r["lesson"]);req(k not in queries and r["source_ids"]==cases[r["key"]]["prompt_ids"],"actual train prompt source");queries[k]=r;verify(r)
  elif r["stage"]=="ca3_write":
   k=(r["wave"],r["lesson"]);req(k not in writes and k in queries and r["key"]==queries[k]["key"]and r["response_content_ids"]==cases[r["key"]]["response_ids"],"actual CA3 write join")
   verify(r);writes[k]=r;before,after=r["n_before"],r["n_after"]
   if lastbank is not None:req(r["bank_before"]==lastbank,"actual CA3 bank chronology")
   lastbank=r["bank_after"]
   if before==0:req(after==1 and r["selected"]==0,"first native pole")
   elif r["old_cosine"]>=.985:req(after==before and r["selected"]==r["old_candidate"],"native merge gate")
   else:req(after==before+1 and r["selected"]==before,"native append gate")
   targets[r["selected"]].add(cases[r["key"]]["word"])
  elif r["stage"]=="writer":
   q=r["receipt"];teacher[(r["wave"],q["role"],q["scored"])]+=1;req(q["scored"]or q["matrix_before"]==q["matrix_after"]and q["w_before"]==q["w_after"],"eventless writer")
  elif r["stage"]=="native_pair_credit":
   credits[r["wave"]]=credits.get(r["wave"],0)+len(r["actual"]);req(all(c["pair_id"]==r["pair_id"]for c in r["actual"]),"native credit source")
  elif r["stage"]=="training":training.append(r);req(r["physical_ticks"]==240 and r["expected_positions"]==48,"fixed actual native training clock")
  elif r["stage"]=="wave_source_summary":summ.append(r)
  elif r["stage"]=="terminal":terminal=r
req(terminal is not None,"terminal missing")
print("SHA",digest.hexdigest(),"stage",dict(stages),"anchor",anchor["sha256"]if anchor else None,"teacher",dict(teacher),"credits",credits,"actual poles source words",{k:sorted(v)for k,v in targets.items()},"terminal",terminal)
if terminal["status"]=="COMPLETE":
 req(len(queries)==len(writes)==72 and sum(teacher.values())==144 and credits=={1:48,2:48,3:48}and len(summ)==len(training)==3,"full actual A72 inventory")
 print("wave actual source",[(s["wave"],s["new"],s["merged"],s["final_poles"],s["trace_statuses"])for s in summ])
 print("panel actual",[(tag,k,r["expected"],r["actual"]["decision_ids"],r["exact"],r["ranks"][0]["feature_sha256"][:12],r["ranks"][0]["score_f32_sha256"][:12],r["ranks"][0].get("rank"),r["ranks"][0].get("margin"))for (tag,k),r in panels.items()])
print("AUDIT PASS")
