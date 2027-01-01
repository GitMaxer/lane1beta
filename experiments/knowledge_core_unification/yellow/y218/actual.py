"""Actual guarded source timeline comparison to qualified original sorted."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y128"))
from selected_archive import selected
def run(seed):
 b=ROOT/"y195/evidence"/f"{seed}-historical_sorted_recovered";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");arc=json.loads(rec.read_text());proof=json.loads(Path(str(b)+".chain.json").read_text())
 pair=json.loads((ROOT/"y213"/f"{seed}.json").read_text())
 assert arc["status"]=="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE"and proof["status"]=="INDEPENDENT_Y195_RECOVERED_CHAIN_PASS"and arc["raw_sha256"]==proof["raw_sha256"]==pair["raw_hashes"]["recovered"]and pair["same126_observables_and_36_paired_nonowner"]
 prior=next(x["sorted"]for x in json.loads((ROOT/"y192/actual.json").read_text())if x["seed"]==seed)
 assert prior["raw_sha256"]==pair["raw_hashes"]["sorted"] and prior["W0"]==pair["W0"]
 keys=prior["source_keys"];P={(u["lesson_id"],u["role"]):u for u in prior["updates"]};A={}
 for d in selected(man,rec,lambda d:d["stage"]in("recovered_floor_guard","recovery_observation")):
  k=(d["lesson_id"],d["role"]);assert k not in A
  if d["role"]=="ONSET":
   r=d["records"];assert [x["source"]for x in r]==keys
   A[k]=dict(role=d["role"],source=d["source"],alpha=d["alpha"],before=[x["before"]for x in r],after=[x["after"]for x in r],native_prediction=[x["native"]for x in r],eligible=[x["eligible"]for x in r])
  else:A[k]=dict(role=d["role"],source=d["source"],alpha=None,before=d["margins_before"],after=d["margins_after"],native_prediction=None,eligible=None)
 assert len(A)==proof["chain_updates"]
 summary=[];timeline={};changed=[]
 for k,r in A.items():
  if k not in P:changed.append(dict(lesson=k,match="new_scored_only"));continue
  old=P[k];assert [x["source"]for x in old["records"]]==keys
  oa=np.array([v["after"]for v in old["records"]]);ob=np.array([v["before"]for v in old["records"]]);a=np.array(r["after"]);b0=np.array(r["before"])
  v=dict(lesson=k[0],role=k[1],source=r["source"],alpha=r["alpha"],before_max_diff=float(np.max(np.abs(b0-ob))),after_max_diff=float(np.max(np.abs(a-oa))),old_positive=int((oa>0).sum()),new_positive=int((a>0).sum()),old_cross=int(np.sum((ob>0)&(oa<=0))),new_cross=int(np.sum((b0>0)&(a<=0))))
  if r["native_prediction"]is not None:
   native=np.array(r["native_prediction"]);opportunity=(native>b0+1e-5)&(b0<=0);gap=native-a
   v.update(native_possible_negative_source_gains=int(opportunity.sum()),guarded_suppressed_negative_source_gains=int(np.sum(opportunity&(gap>1e-5))),suppressed_total=float(np.maximum(gap[opportunity],0).sum()),eligible=sum(r["eligible"]))
  summary.append(v)
 for k in P:
  if k not in A:changed.append(dict(lesson=k,match="old_scored_only"))
 for i,source in enumerate(keys):
  records=[]
  for k,r in A.items():
   o=P.get(k);old=o["records"][i]if o else None
   records.append(dict(lesson=k[0],role=k[1],teacher_source=r["source"],alpha=r["alpha"],old_before=old["before"]if old else None,old_after=old["after"]if old else None,actual_before=r["before"][i],actual_after=r["after"][i],actual_same_state_native_prediction=r["native_prediction"][i]if r["native_prediction"]is not None else None,actual_eligible=r["eligible"][i]if r["eligible"]is not None else None))
  timeline[source]=records
 return dict(seed=seed,raw_hashes=pair["raw_hashes"],case_counts=pair["counts"],match_changes=changed,actual_updates=summary,source_timelines=timeline,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=(3803,3809),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=run(a.seed)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["case_counts"],r["match_changes"])
 if a.seed==3803:print(r["source_timelines"]["train-2-2-giver-0"])
if __name__=="__main__":main()
