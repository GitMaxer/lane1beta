#!/usr/bin/env python3
"""Independent full native A2939 role pilot raw audit, no owner or source edit."""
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
def vec(t):req(t["shape"]==[64]and t["dtype"]=="float32","actual64 query");return struct.unpack("<64f",base64.b64decode(t["b64"],validate=True))
def cosine(a,b):return sum(x*y for x,y in zip(a,b))/math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
h=hashlib.sha256();stages=collections.Counter();panels={};source_rows={};queries={};native_writes={};scoped_writes={};trace_writes=[];teacher=collections.Counter();credits=collections.Counter();training=[];mode_geometry=collections.Counter();post_authority=collections.Counter();terminal=None;anchor=None;lastbank=None;lastside=None;lastnativebank=None;global_words=collections.defaultdict(set);current_key=None;current_selected=None;training_authority=collections.Counter()
with Path(sys.argv[1]).open("rb")as f:
 for line in f:
  h.update(line);r=json.loads(line);stages[r["stage"]]+=1
  if r["stage"]=="start":
   start=r;mode=r["mode"];req(not r["preflight"]and r["seed"]==2939,"fixed independent full cohort");src={x["source_id"]:x for x in r["source_declaration"]};cases={x["key"]:x for x in r["cases"]};req(len(src)==27 and len(cases)==27,"fixed source/teacher inventory")
  elif r["stage"]=="initial_anchor":
   anchor=r;req(hashlib.sha256(json.dumps(r["body"],sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()==r["sha256"]and r["body"]["owner"]==start["owner"],"stock initial-only anchor")
   if len(sys.argv)>2:req(r["sha256"]==sys.argv[2],"exact independent stock anchor")
  elif r["stage"]=="panel":
   k=(r["tag"],r["key"]);req(k not in panels,"duplicate panel");panels[k]=r;verify(r["events"])
   req(sum(e["stage"]=="physical"for e in r["events"])==r["actual"]["physical_ticks"]and len(r["ranks"])==len(r["receipts"]),"actual physical")
   for q,w in zip(r["ranks"],r["receipts"]):
    b=base64.b64decode(q["score_f32_b64"],validate=True);req(len(b)==50257*4 and hashlib.sha256(b).hexdigest()==q["score_f32_sha256"],"full score bytes")
    v=struct.unpack("<50257f",b);req(all(map(math.isfinite,v)),"finite scores")
    if q["eventful"]:
     req(max(range(len(v)),key=v.__getitem__)==q["winner"]==w["argmax"],"raw full vocab winner")
     if q["target"]is not None:req(1+sum(x>v[q["target"]]for x in v)==q["rank"],"raw rank")
   want=cases[r["key"]]["response_ids"]+[50256]if cases[r["key"]]["response"]is not None else []
   actual=r["actual"]
   if want:req(r["exact"]==(actual["decision_ids"]==want and actual["learned_eos"]and actual["eventless_decisions"]==0 and actual["observed_output"].strip()==cases[r["key"]]["response"]),"genuine learned EOS")
   if r["scoped"]:
    beg=[e for e in r["scoped"]if e["stage"]=="scoped_query_begin"];sel=[e for e in r["scoped"]if e["stage"]=="scoped_selected_row"];req(len(beg)==len(sel)==1,"actual scoped source/row")
    key=beg[0]["key"];issued=[e for e in r["scoped"]if e["stage"]=="scoped_cleanup"and e["authority"]]
    if sel[0]["authority"]:req(sel[0]["row"]in source_rows and source_rows[sel[0]["row"]][0]==key and any(e["row"]==sel[0]["row"]for e in issued),"explicit source row")
    aps=[e for e in r["scoped"]if e["stage"]=="scoped_apical"and e["row"]is not None]
    req(all(e["row"]==sel[0]["row"]and source_rows[e["row"]][0]==key for e in aps),"explicit actual transformed apical row")
    if r["tag"]=="negative":req(not issued and not aps,"unsupported scoped false authority")
    post_authority[(r["tag"],r["split"],"selected")]+=int(sel[0]["authority"]);post_authority[(r["tag"],r["split"],"apical")]+=bool(aps)
    for e in r["scoped"]:
     if e["stage"]=="scoped_cleanup"and e["geometry"]is not None:req(abs(e["geometry"]["actual_cosine"]-math.cos(.25))<2e-6 and e["geometry"]["blocks"]==[24,24,8,8],"fixed actual physical role angle")
  elif r["stage"]=="train_query":
   k=(r["wave"],r["lesson"]);req(k not in queries and r["source_ids"]==cases[r["key"]]["prompt_ids"],"actual train prompt source");queries[k]=r;verify(r)
  elif r["stage"]=="scoped_ca3_write":
   k=len(scoped_writes);scoped_writes[k]=r;d=src[r["source"]];role=d["requested_role"];role=("receiver"if role=="giver"else"giver")if mode=="opposite"else role
   occ=[x for x in d["occurrences"]if x["role"]==role];req(len(occ)==1 and r["key"]==["note_transfer_v1",role,"person",occ[0]["literal"]]and r["input_raw_sha"]==d["raw_sha256"],"source-only actual role key")
   if lastbank is not None:req(r["bank_before"]==lastbank and r["side_before"]==lastside,"scoped bank/sidecar chronology")
   lastbank=r["bank_after"];lastside=r["side_after"]
  elif r["stage"]=="ca3_write":
   k=(r["wave"],r["lesson"]);req(k not in native_writes and k in queries and queries[k]["key"]==r["key"]and r["response_content_ids"]==cases[r["key"]]["response_ids"],"actual native CA3 query/write join")
   verify(r);native_writes[k]=r;n=r["n_before"];after=r["n_after"];idx=r["selected"]
   if lastnativebank is not None:req(r["bank_before"]==lastnativebank,"native bank chronology")
   lastnativebank=r["bank_after"];global_words[idx].add(cases[r["key"]]["word"])
   if mode in("stock","fallback"):
    if n==0:req(after==1 and idx==0,"native first pole")
    elif r["old_cosine"]>=.985:req(after==n and idx==r["old_candidate"],"native merge")
    else:req(after==n+1 and idx==n,"native append")
   else:
    sr=scoped_writes[len(native_writes)-1];req(sr["row"]==idx and sr["source"]==r["key"],"actual source-stage to native row")
    q=vec(r["q"]);candidate=[(cosine(q,p),i)for i,(key,p)in source_rows.items()if key==sr["key"]]
    expected="APPEND";best=None
    if candidate:
     score,best=max(candidate,key=lambda t:(t[0],-t[1]));req(abs(score-.985)>1e-6,"native source tie should abstain")
     if score>.985+1e-6:expected="MERGE"
    req(sr["admission"]==expected and (idx==best if expected=="MERGE"else idx==n),"source-only merge admission")
    source_rows[idx]=(sr["key"],vec(r["pole_after"]))
  elif r["stage"]=="scoped_native_trace":trace_writes.append(r);req(r["row"]==scoped_writes[len(trace_writes)-1]["row"],"actual explicit trace row")
  elif r["stage"]=="writer":
   q=r["receipt"];teacher[(r["wave"],q["role"],q["scored"])]+=1;req(q["scored"]or q["matrix_before"]==q["matrix_after"]and q["w_before"]==q["w_after"],"eventless writer")
  elif r["stage"]=="native_pair_credit":credits[r["wave"]]+=len(r["actual"]);req(all(c["pair_id"]==r["pair_id"]for c in r["actual"]),"teacher source")
  elif r["stage"]=="training":training.append(r);req(r["physical_ticks"]==320 and r["expected_positions"]==64,"fixed real native wave")
  elif r["stage"]=="scoped_query_begin":current_key=r["key"];current_selected=None
  elif r["stage"]=="scoped_cleanup":
   if r["geometry"]is not None:req(abs(r["geometry"]["actual_cosine"]-math.cos(.25))<2e-6,"actual geometry angle");mode_geometry[mode]+=1
   if r["authority"]:req(r["row"]in source_rows and source_rows[r["row"]][0]==current_key,"actual train source eligible row")
  elif r["stage"]=="scoped_selected_row":
   if r["authority"]:req(r["row"]in source_rows and source_rows[r["row"]][0]==current_key,"actual train explicit row");current_selected=r["row"];training_authority["selected"]+=1
  elif r["stage"]=="scoped_apical"and r["row"]is not None:
   req(r["row"]==current_selected and source_rows[r["row"]][0]==current_key,"actual train explicit transformed apical row");training_authority["apical"]+=1
  elif r["stage"]=="terminal":terminal=r
req(terminal is not None,"terminal missing")
print("SHA",h.hexdigest(),"mode",mode,"stage",dict(stages),"anchor",anchor["sha256"]if anchor else None,"teacher",dict(teacher),"credits",dict(credits),"actual role rows",[(i,k)for i,(k,p)in source_rows.items()],"native row response words",{k:sorted(v)for k,v in global_words.items()},"geometry",dict(mode_geometry),"authority",dict(post_authority),"training_authority",dict(training_authority),"terminal",terminal)
if terminal["status"]=="COMPLETE":
 req(len(queries)==len(native_writes)==96 and sum(teacher.values())==192 and credits=={1:64,2:64,3:64}and len(training)==3,"full actual96 inventory")
 if mode not in("stock","fallback"):req(len(scoped_writes)==len(trace_writes)==96,"actual scoped writer trace inventory")
 learned={k:r for (tag,k),r in panels.items()if tag=="post-A"};req(len(learned)==16,"full role panel")
 groups=collections.defaultdict(list)
 for k,r in learned.items():
  split,pair,order,role,template=k.split("-");groups[split,pair,order,template].append(r["exact"])
 both=collections.Counter();den=collections.Counter()
 for (split,*_),vals in groups.items():req(len(vals)==2,"role swap pair");den[split]+=1;both[split]+=all(vals)
 print("paired learned both roles",dict(both),dict(den))
 print("actual post",[(k,r["expected"],r["actual"]["decision_ids"],r["exact"],r["ranks"][0]["feature_sha256"][:12],r["ranks"][0]["score_f32_sha256"][:12],r["ranks"][0].get("rank"),r["ranks"][0].get("margin"))for k,r in learned.items()])
print("AUDIT PASS")
