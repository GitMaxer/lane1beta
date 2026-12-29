#!/usr/bin/env python3
"""Independent audit of actual role-witness native preflight only."""
import base64,collections,hashlib,json,math,struct,sys
from pathlib import Path
def req(v,m):
 if not v:raise RuntimeError(m)
def verify(x):
 if isinstance(x,dict):
  if set(x)=={"shape","dtype","sha256","b64"}:
   b=base64.b64decode(x["b64"],validate=True);item={"float32":4,"float64":8,"int64":8,"int32":4,"int16":2,"int8":1,"uint8":1,"bool":1}[x["dtype"]]
   req(hashlib.sha256(b).hexdigest()==x["sha256"]and len(b)==math.prod(x["shape"])*item,"raw tensor bytes")
  else:
   for y in x.values():verify(y)
 elif isinstance(x,(list,tuple)):
  for y in x:verify(y)
h=hashlib.sha256();stages=collections.Counter();panels={};rows={};writes=[];traces=[];off=None;rev=None;terminal=None;lastbank=None;lastside=None
with Path(sys.argv[1]).open("rb")as f:
 for line in f:
  h.update(line);r=json.loads(line);stages[r["stage"]]+=1
  if r["stage"]=="start":
   start=r;req(r["preflight"]and r["seed"]==2931 and r["mode"]=="witness_geometry"and len(r["source_declaration"])==27,"fixed preflight")
   src={x["source_id"]:x for x in r["source_declaration"]}
  elif r["stage"]=="panel":
   panels[r["tag"],r["key"]]=r;verify(r["events"])
   req(sum(e["stage"]=="physical"for e in r["events"])==r["actual"]["physical_ticks"]and len(r["ranks"])==len(r["receipts"]),"actual physical")
   for q,w in zip(r["ranks"],r["receipts"]):
    b=base64.b64decode(q["score_f32_b64"],validate=True);req(len(b)==50257*4 and hashlib.sha256(b).hexdigest()==q["score_f32_sha256"],"actual full score")
    v=struct.unpack("<50257f",b);req(all(map(math.isfinite,v)),"finite score")
    if q["eventful"]:req(max(range(len(v)),key=v.__getitem__)==q["winner"]==w["argmax"],"native winner")
  elif r["stage"]=="scoped_ca3_write":
   req(r["source"]in src and src[r["source"]]["split"]=="train","actual source admission")
   decl=src[r["source"]];sel=[o for o in decl["occurrences"]if o["role"]==decl["requested_role"]]
   req(len(sel)==1 and r["key"]==["note_transfer_v1",sel[0]["role"],"person",sel[0]["literal"]]and r["input_raw_sha"]==decl["raw_sha256"],"source witness key")
   if lastbank is not None:req(r["bank_before"]==lastbank and r["side_before"]==lastside,"staged bank chronology")
   lastbank=r["bank_after"];lastside=r["side_after"]
   req(r["admission"]=="APPEND"and r["row"]==len(rows),"independent distinct role rows")
   rows[r["row"]]=r["key"];writes.append(r)
  elif r["stage"]=="scoped_native_trace":traces.append(r)
  elif r["stage"]=="off_parity":off=r
  elif r["stage"]=="revocation":rev=r
  elif r["stage"]=="terminal":terminal=r
req(terminal and terminal["status"]=="MECHANICAL_COMPLETE"and off and rev,"terminal mechanical gate")
req(len(writes)==len(traces)==4 and all(x["row"]==y["row"]and y["status"]=="unique"for x,y in zip(writes,traces)),"actual writer+trace rows")
for key in ("train-0-0-giver-0","train-0-0-receiver-0"):
 a,b=panels["off-reference",key],panels["off-repeat",key]
 req(all(a[k]==b[k]for k in ("actual","ranks","receipts","events","owner_after"))and a["owner_after"]==start["owner"],"exact OFF parity")
pos=0;apical=0;neg=0;revoked=0;angles=[]
for (tag,k),r in panels.items():
 if tag.startswith("off"):continue
 begin=[e for e in r["scoped"]if e["stage"]=="scoped_query_begin"];req(len(begin)==1,"actual source query")
 key=begin[0]["key"];selected=[e for e in r["scoped"]if e["stage"]=="scoped_selected_row"];req(len(selected)==1,"actual scoped row")
 issued=[e for e in r["scoped"]if e["stage"]=="scoped_cleanup"and e["authority"]]
 for e in r["scoped"]:
  if e["stage"]=="scoped_cleanup"and e["geometry"]is not None:
   a=e["geometry"]["actual_cosine"];req(abs(a-math.cos(.25))<2e-6 and e["geometry"]["blocks"]==[24,24,8,8],"fixed actual physical role angle")
   angles.append(a)
 if selected[0]["authority"]:req(selected[0]["row"]in rows and rows[selected[0]["row"]]==key and any(e["row"]==selected[0]["row"]for e in issued),"explicit actual selected-source row")
 ap=[e for e in r["scoped"]if e["stage"]=="scoped_apical"and e["row"]is not None]
 req(all(e["row"]==selected[0]["row"]and rows[e["row"]]==key for e in ap),"native explicit apical row")
 if tag=="revoked":req(not issued and not ap and not selected[0]["authority"],"revoked actual source read");revoked+=1
 elif r["split"]=="negative":req(not issued and not ap and not selected[0]["authority"],"unsupported actual source read");neg+=1
 else:
  pos+=selected[0]["authority"];apical+=bool(ap)
req(pos>=2 and apical>=1 and neg==3 and revoked==2 and rev["sidecar_rows_retained"]==4,"preflight independent positive/negative/revocation gate")
print("ACTUAL PREFLIGHT AUDIT PASS",h.hexdigest(),dict(stages),"rows",rows,"positive",pos,"apical",apical,"negative",neg,"revoked",revoked,"matched_angles",len(angles),"terminal",terminal)
