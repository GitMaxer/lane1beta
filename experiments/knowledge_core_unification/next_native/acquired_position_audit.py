import json,base64,hashlib,struct,math,sys,collections,pathlib
p=pathlib.Path(sys.argv[1]);h=hashlib.sha256();stages=collections.Counter();tags=collections.Counter();writer=collections.Counter();credits=collections.Counter();panel_exact=collections.Counter();physical=collections.Counter();last=None;cases={};rowkeys=set();initial=None;bad=[]
def req(v,m):
 if not v:raise RuntimeError(m)
with p.open("rb")as f:
 for line in f:
  h.update(line);r=json.loads(line);stages[r["stage"]]+=1;last=r
  if r["stage"]=="start":
   req(initial is None and r["source"]["runtime"]=="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71" and r["seed"]==2903,"source/seed")
   initial=r["owner"];cases={x["key"]:x for x in r["cases"]};req(len(cases)==39,"case inventory")
  elif r["stage"]=="panel":
   tag,k=r["tag"],r["case"];req((tag,k)not in rowkeys and k in cases,"panel identity");rowkeys.add((tag,k));tags[tag]+=1;panel_exact[tag]+=bool(r["exact"]);physical[tag]+=r["ticks"]
   want=cases[k]["response_ids"]+[50256]if cases[k]["response"]is not None else []
   actual=r["actual"];req(r["expected"]==(want if want else None),"expected ids declaration");req(len(r["ranks"])==len(r["receipts"]) and r["ticks"]==actual["physical_ticks"],"actual rank/window inventory")
   for q,w in zip(r["ranks"],r["receipts"]):
    b=base64.b64decode(q["score_f32_b64"],validate=True);req(len(b)==50257*4 and hashlib.sha256(b).hexdigest()==q["score_f32_sha256"],"full score bytes")
    v=struct.unpack("<50257f",b);req(all(map(math.isfinite,v)),"finite scores")
    req(q["position"]==w["position"] and q["prefix"]==w["prefix"] and q["eventful"] is w["eventful"],"native window join")
    if q["eventful"]:
     win=max(range(len(v)),key=v.__getitem__);req(win==w["argmax"]==q["winner"],"native score winner")
     target=q["target"]
     if target is not None:
      req(q["rank"]==1+sum(x>v[target]for x in v) and q["worst_rank"]==sum(x>=v[target]for x in v),"raw score rank")
     if target is not None and target!=50256:req(abs(q["target_eos_margin"]-(v[target]-v[50256]))<=1e-6,"target-v-EOS margin")
   if want:req(r["exact"]==(actual["decision_ids"]==want and actual["learned_eos"] and actual["eventless_decisions"]==0 and actual["observed_output"].strip()==cases[k]["response"]),"exact learned EOS")
  elif r["stage"]=="writer":
   q=r["receipt"];writer[(r["wave"],q["mode"],q["role"],q["scored"])]+=1
   req(q["lesson_id"]==r["lesson_id"] and q["role"]==("STOP"if q["target"]==50256 else "ONSET"if q["position"]==0 else "CONTINUE"),"actual writer role")
   req(q["scored"] or (q["matrix_before"]==q["matrix_after"] and q["w_before"]==q["w_after"]),"eventless update")
  elif r["stage"]=="native_pair_credit":
   credits[(r["wave"],r["mode"])]+=len(r["actual"]);req(all(x["pair_id"]==r["pair_id"] for x in r["actual"]),"credit source")
  elif r["stage"]=="training":
   physical[(r["wave"],r["mode"])]+=r["physical_ticks"];req(r["end_tick"]-r["start_tick"]==r["physical_ticks"] and r["scored"]+r["eventless"]==r["expected_positions"],"actual training schedule")
req(last and last["stage"]=="terminal","terminal missing")
print("SHA",h.hexdigest(),"stages",dict(stages),"panels",dict(tags),"exact",dict(panel_exact),"physical",dict(physical),"writer",dict(writer),"credits",dict(credits),"terminal",last)
