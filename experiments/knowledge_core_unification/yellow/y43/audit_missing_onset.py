"""Actual missing ONSET preflight: no fabricated source vulnerability."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
def run(path):
 H=hashlib.sha256();hist=defaultdict(set);credits=defaultdict(list);writes=[];phases=[];waves=[];start=None;t=None;selected=[]
 for l in path.open("rb"):
  H.update(l);r=json.loads(l)
  if r["stage"]=="start":start=r
  elif r["stage"]=="margin_guard":hist[r["lesson_id"].split("-",2)[2]].add(r["role"])
  elif r["stage"]=="native_pair_credit":credits[r["lesson_id"].split("-",2)[2]].append(dict(wave=r["wave"],positions=[(v["target_position"],v["loss_status"])for v in r["actual"]]))
  elif r["stage"]=="relation_ca3_write":writes.append(r)
  elif r["stage"]=="phase_result":phases.append(r)
  elif r["stage"]=="wave_anchor":waves.append(r)
  elif r["stage"]=="selection":selected.append(r["phase"])
  elif r["stage"]=="terminal":t=r
 assert start["seed"]==t["seed"]==3779 and start["arm"]==t["arm"] and t["status"]=="FAIL"and t["error"]=="actual scored training-only feature inventory"
 phase=len(phases)+1;expected=18*phase
 assert len({w["row"]for w in writes})==expected and len(writes)==54*phase+12*max(0,phase-2)
 sources={w["source"]for w in writes};onset={s for s,v in hist.items()if "ONSET"in v};missing=sources-onset
 assert missing and onset<=sources and len(credits)==expected and set(credits)==sources
 for s in missing:
  assert all(all(status=="eventless"for pos,status in c["positions"]if pos==0)for c in credits[s])
 assert [r["phase"]for r in phases]==list(range(1,phase))and selected==list(range(2,phase))
 assert waves[-1]["clock"]==10*len(writes)
 return dict(status="INDEPENDENT_Y43_ACTUAL_MISSING_ONSET_VERIFIED",seed=t["seed"],arm=t["arm"],actual_acquisitions=len(writes),actual_train_ticks=waves[-1]["clock"],actual_current_source_rows=expected,actual_scored_ONSET=len(onset),missing_ONSET={s:credits[s]for s in sorted(missing)},last_completed_phase=phase-1,phases=phases,raw_bytes=path.stat().st_size,raw_sha256=H.hexdigest(),execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print(r["seed"],r["arm"],r["actual_current_source_rows"],r["actual_scored_ONSET"],r["missing_ONSET"])
if __name__=="__main__":main()
