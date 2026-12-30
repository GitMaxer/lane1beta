"""Independently verify the exact native pre-treatment eventless blocker."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
def run(path):
 H=hashlib.sha256();credit={};hist={};stage=Counter();t=None;start=None;rows={};train=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"];stage[st]+=1
  if st=="start":start=d
  elif st=="native_pair_credit":
   k=d["lesson_id"].split("-",2)[2];assert k not in credit;credit[k]=d
  elif st=="margin_guard":
   k=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");assert pos not in hist.setdefault(k,{})
   hist[k][pos]=d
  elif st=="relation_native_trace":
   k=d["source"];assert k not in rows and d["fact_status"]=="QUALIFIED";rows[k]=d["row"]
  elif st=="training":train=d
  elif st=="terminal":t=d
 assert start["seed"]==t["seed"]==3491 and t["status"]=="FAIL"and t["error"]=="full actual scored source inventory"and len(credit)==len(rows)==len(hist)==18 and len(set(rows.values()))==18
 assert train["physical_ticks"]==180 and stage["payload"]==18 and not any(stage[k]for k in ("wake_ready","wake_debt_forecast","actual_swr_callback","phase_transition"))
 missing=[]
 for k,c in credit.items():
  assert len(c["actual"])==2 and all(r["pair_id"]==c["pair_id"]and r["target_position"]==j for j,r in enumerate(c["actual"]))
  for j,r in enumerate(c["actual"]):
   if j not in hist[k]:
    assert not r["mesh_event_available"]and r["loss_status"]=="eventless"
    missing.append(dict(source=k,pair_id=c["pair_id"],position=j,loss_status=r["loss_status"],mesh_event_available=r["mesh_event_available"]))
 assert len(missing)==1 and missing[0]["position"]==1 and sum(len(v)for v in hist.values())==35
 return dict(status="INDEPENDENT_Y114_NATIVE_PRETREATMENT_EVENTLESS_BLOCKER",seed=t["seed"],arm=start["arm"],raw_sha256=H.hexdigest(),raw_bytes=path.stat().st_size,training_ticks=180,qualified_rows=18,actual_scored_positions=35,missing=missing,sleep_ticks=0,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.raw)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d)
if __name__=="__main__":main()
