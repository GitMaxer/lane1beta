"""Detached causal-history source contrast on actual Y08 training receipts.
Only source cue/context and observed prior ONSET vectors/chronology participate.
Final held source read geometry is evaluation only; no answer IDs, W reconstruction,
native rollout, teacher-target arithmetic or policy tuning.
"""
import argparse,json,hashlib,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from absent_answer_axis_audit import PINS,PIN_NATIVE,CONTEXTS,EPS,req,vec,unit,cosine,load,pair_groups,difference

def history(name,path):
 req(name in ("2963-stock","2963-protect","2971-stock","2971-protect"),"fixed actual arms")
 h=hashlib.sha256();start=None;records=[];writers={};guards={};terminal=None
 with Path(path).open("rb")as f:
  for line in f:
   h.update(line);x=json.loads(line)
   if x["stage"]=="start":
    start=x;req(x["source"]==PIN_NATIVE,"native source")
    decl={r["source_id"]:r for r in x["source_declaration"]}
   elif x["stage"]=="writer":
    r=x["receipt"];k=(r["lesson_id"],r["position"]);req(k not in writers,"actual writer receipt unique");writers[k]=r
   elif x["stage"]=="margin_guard"and x["role"]=="ONSET":
    k=x["lesson_id"];req(k not in guards,"actual guard event unique");guards[k]=x;records.append(k)
   elif x["stage"]=="terminal":terminal=x
 req(start is not None and terminal["status"]=="COMPLETE"and h.hexdigest()==PINS[name]and len(writers)==144,"exact complete acquired source run")
 expected={k for(k,pos),w in writers.items()if pos==0 and w["scored"]}
 req(set(guards)==expected,"all scored actual ONSET guard reads")
 out=[];before=-1
 for k in records:
  g=guards[k];w=writers[k,0];sid=k.split("-",2)[2];d=decl[sid]
  req(d["split"]=="train"and w["scored"]and w["ticks"]==g["ticks"]and w["w_before"]==g["teacher_w_before"]and g["ticks"]==sorted(g["ticks"])and g["ticks"][0]>before,"ordered actual writer/feature chronology")
  before=g["ticks"][-1]
  # Actual rank-one feature captured directly by original guard. Do not equate
  # its typed digest to the separate writer 'direction_sha' (different semantics).
  v=vec(g["feature"],516);q=unit(v);req(q is not None,"genuine nonzero scored feature")
  out.append(dict(source_id=sid,key=tuple(d["address"]),context=d["context"]["literal"],wrapper=d["wrapper"],wave=int(k.split("-")[0][4:]),tick=before,lesson_id=k,
                  feature=q,feature_sha=g["feature"]["sha256"],writer_w_before=w["w_before"]))
 return out

def evaluate(name,path):
 train=history(name,path)
 rows,meta=load(name,path);final=pair_groups(rows,"context","held_wrapper")
 req(len(final)==4,"fixed final forward held geometry")
 result=[];bank=defaultdict(list)
 for r in train:
  if r["key"][1]!="giver":continue
  old=bank[r["key"]];other=[p for p in old if p["context"]!=r["context"]];same=[p for p in old if p["context"]==r["context"]]
  if other and same:
   o=other[-1];s=same[-1]
   lag=r["tick"]-o["tick"]
   # Closest available prior SAME-context lag, fixed time-only selection.
   m=min(same,key=lambda p:(abs((r["tick"]-p["tick"])-lag),-p["tick"]))
   sign=1 if r["context"]==CONTEXTS[1]else -1
   target=difference(final[r["key"]],"read")
   ds={}
   for tag,p in (("opposite",o),("same_latest",s),("same_closest_lag",m)):
    vec=sign*(r["feature"]-p["feature"]);cc=cosine(vec,target)
    ds[tag]=dict(prior=p["lesson_id"],lag=r["tick"]-p["tick"],prior_wrapper=p["wrapper"],prior_feature_sha=p["feature_sha"],
                 norm=float(np.linalg.norm(vec)),cos_to_final_source_axis=cc,positive=cc is not None and cc>EPS)
   result.append(dict(lesson=r["lesson_id"],source=r["source_id"],context=r["context"],wave=r["wave"],wrapper=r["wrapper"],tick=r["tick"],feature_sha=r["feature_sha"],comparisons=ds))
  bank[r["key"]].append(r)
 stats={}
 for wave in ("all",1,2,3):
  rr=[x for x in result if wave=="all"or x["wave"]==wave];d={}
  for tag in ("opposite","same_latest","same_closest_lag"):
   v=[x["comparisons"][tag]for x in rr];vv=[x["cos_to_final_source_axis"]for x in v if x["cos_to_final_source_axis"] is not None]
   d[tag]=dict(rows=len(v),nonzero=len(vv),positive=sum(x["positive"]for x in v),mean_cos=float(np.mean(vv))if vv else None,median_lag=float(np.median([x["lag"]for x in v]))if v else None,mean_norm=float(np.mean([x["norm"]for x in v]))if v else None)
  stats[str(wave)]=d
 return dict(name=name,actual_scored_onsets=len(train),actual_forward_onsets=sum(r["key"][1]=="giver"for r in train),eligible_history_pairs=len(result),stats=stats,rows=result,
  scope="Actual causal sequential feature history, no same-state intervention. Final held source axis is evaluation only. Same-context closest-lag and latest drift controls; exact lag equality not guaranteed. No lexical output or target used in source difference.")
if __name__=="__main__":
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 a=argparse.ArgumentParser();a.add_argument("name");a.add_argument("path");z=a.parse_args();print(json.dumps(evaluate(z.name,z.path),sort_keys=True,separators=(",",":"),allow_nan=False))
