#!/usr/bin/env python3
"""Independent exact capture audit, read-only after terminal."""
import hashlib,base64,json,struct,math,sys,collections
from pathlib import Path
def req(v,m):
 if not v:raise RuntimeError(m)
def hashed(x):return None if x is None else x["sha256"]
def verify_tensor(x):
 if x is None:return
 b=base64.b64decode(x["b64"],validate=True);req(hashlib.sha256(b).hexdigest()==x["sha256"],"tensor bytes")
 item={"float32":4,"float64":8,"int64":8,"int32":4,"int16":2,"int8":1,"uint8":1,"bool":1}[x["dtype"]]
 req(len(b)==math.prod(x["shape"])*item,"tensor shape/dtype")
def recursively(x):
 if isinstance(x,dict):
  if set(x)=={"shape","dtype","sha256","b64"}:verify_tensor(x)
  else:
   for v in x.values():recursively(v)
 elif isinstance(x,(list,tuple)):
  for v in x:recursively(v)
p=Path(sys.argv[1]);h=hashlib.sha256();rows={}
with p.open("rb")as f:
 for line in f:
  h.update(line);r=json.loads(line)
  if r["stage"]=="start":start=r
  elif r["stage"]=="case":
   k=(r["mode"],r["key"]);req(k not in rows,"duplicate actual case");rows[k]=r
   req(r["owner_after"]==start["owner"],"owner drift")
   events=r["events"];recursively(events);phys=[x for x in events if x["stage"]=="physical"];req(len(phys)==r["actual"]["physical_ticks"] and all(z["tick"]==z["before"]+1 for z in phys),"physical tick")
   req(len(r["ranks"])==len(r["receipts"]),"score inventory")
   for q,w in zip(r["ranks"],r["receipts"]):
    b=base64.b64decode(q["score_f32_b64"],validate=True);req(len(b)==50257*4 and hashlib.sha256(b).hexdigest()==q["score_f32_sha256"],"score SHA")
    v=struct.unpack("<50257f",b);req(all(map(math.isfinite,v)),"scores finite")
    if q["eventful"]:
     req(max(range(len(v)),key=v.__getitem__)==q["winner"]==w["argmax"],"native winner")
     t=q["target"]
     if t is not None:req(sum(x>v[t]for x in v)+1==q["rank"],"rank")
  elif r["stage"]=="terminal":terminal=r
req(terminal["status"]=="COMPLETE" and len(rows)==len(start["keys"])*len(start["modes"])==24,"terminal inventory")
def ev(r,stage):return [e for e in r["events"]if e["stage"]==stage]
def sig(r,stage,field):
 return [hashed(e[field])for e in ev(r,stage)]
def one(r,stage):
 v=ev(r,stage);req(len(v)==1,stage);return v[0]
physical_fields=("input","weights","spikes","mesh","winner","final","router")
def phys_sig(r,prep):
 return [[e["active"],*[hashed(e[k])for k in physical_fields]]for e in ev(r,"physical")if (e["prep"] if prep else not e["prep"] and e["position"]==0)]
for key in start["keys"]:
 rr=[one(rows[(m,key)],"ordered_residual")for m in ("ordered","sham","opposite")]
 req(len({hashed(e["native"]) for e in rr})==len({hashed(e["raw"])for e in rr})==len({hashed(e["original"])for e in rr})==1,"same source residual controls")
 req(max(e["cosine"]for e in rr)-min(e["cosine"]for e in rr)<3e-6,"equal control angle")
for mode in start["modes"]:
 for ka,kb in (("A-0-0","A-1-0"),("A-0-2","A-1-2"),("A-2-0","A-3-0")):
  a,b=rows[(mode,ka)],rows[(mode,kb)]
  qa,qb=one(a,"selected_query"),one(b,"selected_query")
  print(json.dumps(dict(mode=mode,pair=[ka,kb],raw=hashed(one(a,"raw_query")["vector"])==hashed(one(b,"raw_query")["vector"]),primary=[e["selected"]for e in ev(a,"primary_filter")]==[e["selected"]for e in ev(b,"primary_filter")],
   vectors_a=[(e["caller"],e["ids"],hashed(e["vector"])[:12])for e in ev(a,"stimulus_vector")],vectors_b=[(e["caller"],e["ids"],hashed(e["vector"])[:12])for e in ev(b,"stimulus_vector")],
   cleanup_a=[(hashed(e["q"])[:12],hashed(e["sdr"])[:12]if e["sdr"]else None,hashed(e["pole"])[:12],e["top_index"],e["resonance"])for e in ev(a,"ca3_cleanup")],cleanup_b=[(hashed(e["q"])[:12],hashed(e["sdr"])[:12]if e["sdr"]else None,hashed(e["pole"])[:12],e["top_index"],e["resonance"])for e in ev(b,"ca3_cleanup")],
   selected=hashed(qa["q"])==hashed(qb["q"]),indices=[qa["indices"],qb["indices"]],prep_same=phys_sig(a,True)==phys_sig(b,True),first_physical_same=phys_sig(a,False)==phys_sig(b,False),
   decoder_query=ev(a,"decoder_component")[0]["q"]["sha256"]==ev(b,"decoder_component")[0]["q"]["sha256"],read=a["ranks"][0]["feature_sha256"]==b["ranks"][0]["feature_sha256"],scores=a["ranks"][0]["score_f32_sha256"]==b["ranks"][0]["score_f32_sha256"],winners=[a["ranks"][0].get("winner"),b["ranks"][0].get("winner")]),sort_keys=True))
print("AUDIT PASS",h.hexdigest(),terminal)
