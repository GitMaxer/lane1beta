"""Actual matched cohort parity before replay and original control rerun."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
FIELDS=("actual","ranks","receipts","scoped","events","sidecar_after")
def read(path):
 H=hashlib.sha256();P={};ph=[];start=None;t=None;rec=[];trains=[]
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);s=d["stage"]
  if s=="start":start=d
  elif s=="panel" and d["tag"].startswith("phase-"):
   P[d["tag"],d["key"]]=dict(fields={k:sha(d[k])for k in FIELDS},exact=d["exact"],eval_ticks=d["actual"]["physical_ticks"])
  elif s=="phase_result":ph.append(d)
  elif s=="probe_recovery":rec.append(d)
  elif s=="training":trains.append(d)
  elif s=="terminal":t=d
 assert t["status"]=="COMPLETE"and t["train_ticks"]==2520 and len(trains)==15 and len(P)==18+2*(36+54+72)and len(ph)==4
 return dict(raw_sha=H.hexdigest(),panels=P,phases=ph,start=start,terminal=t,probes=rec,trains=trains)
def compare(a,b,tags):
 P=a["panels"];Q=b["panels"];K={k for k in P if k[0]in tags};assert K=={k for k in Q if k[0]in tags}
 return dict(panels=len(K),exact_fields={f:sum(P[k]["fields"][f]==Q[k]["fields"][f]for k in K)for f in FIELDS},exact_outcomes=sum(P[k]["exact"]==Q[k]["exact"]for k in K))
def run(root,original):
 arms=("benefit_old","risk_old","random_old");R={a:read(root/f"3779-{a}.jsonl")for a in arms};base=R["benefit_old"]
 for a,v in R.items():
  assert v["start"]["seed"]==3779 and v["start"]["cases"]==base["start"]["cases"] and v["start"]["source_declaration"]==base["start"]["source_declaration"]
  assert [x["lessons"]for x in v["trains"]if x["wave"]not in (7,11,15)]==[x["lessons"]for x in base["trains"]if x["wave"]not in (7,11,15)]
 B={a:compare(base,R[a],("phase-1","phase-2-pre"))for a in arms[1:]}
 for a,x in B.items():assert x["panels"]==54 and all(v==54 for v in x["exact_fields"].values())
 parity={}
 for a in arms[1:]:
  old=read(original/f"3779-{a}.jsonl");parity[a]=compare(old,R[a],tuple(k[0]for k in base["panels"]))
  # current probe extension is expected not to change old controls,
  # but do not assume entire observable parity without actual receipts.
 out={a:dict(raw_sha=v["raw_sha"],final=v["terminal"]["final_exact"],original_acquired=v["terminal"]["original_acquired_exact"],original_retained=v["terminal"]["original_retained"],eventful=v["terminal"]["eventful"],learned_EOS=v["terminal"]["learned_EOS"],phases=[{k:x[k]for k in ("phase","pre_exact","post_exact","old_before","old_after","new_before","new_after","retained_prior","retained_pre_old","retained_pre_new","original_retained")}for x in v["phases"]],held_physical_eval_ticks=sum(p["eval_ticks"]for p in v["panels"].values()),training_source_probe_ticks=sum(p["physical_eval_ticks"]for p in v["probes"]),actual_recovered_count=sum(p["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"for p in v["probes"]),training_ticks=2520)for a,v in R.items()}
 return dict(seed=3779,initial_baseline_parity=B,original_control_parity=parity,arms=out,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("revised",type=Path);p.add_argument("original",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.revised,a.original)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d)
if __name__=="__main__":main()
