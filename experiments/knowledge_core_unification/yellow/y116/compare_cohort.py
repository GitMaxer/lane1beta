"""Cross-arm native natural-wake exact baseline and retention parity."""
import argparse,hashlib,json
from pathlib import Path
from collections import defaultdict
def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
FIELDS=("actual","ranks","receipts","scoped","events","sidecar_after")
BASE=("physiology","physical_receipt","phase_transition","phase_report","native_window_selection","actual_swr_callback","wake_gate_observation","wake_ready","utility_frozen","wake_projector_chunk","probe_recovery","wake_debt_forecast","historical_position_inventory","current_wake_gain_forecast")
def read(path):
 H=hashlib.sha256();P={};B=defaultdict(list);t=None
 with path.open("rb")as f:
  for l in f:
   H.update(l);d=json.loads(l);st=d["stage"]
   if st=="panel":
    k=d["tag"],d["key"];assert k not in P
    P[k]=dict(exact=d["exact"],fields={f:sha(d[f])for f in FIELDS},physical_ticks=d["actual"]["physical_ticks"])
   elif st in BASE:
    B[st].append(sha({k:v for k,v in d.items()if k!="arm"and not(st=="probe_recovery"and k=="owner")and not(st=="current_wake_gain_forecast"and k=="selected_decision")}))
   elif st=="terminal":t=d
 assert t["status"]=="COMPLETE" and len(P)==72 and t["postwake_physical_ticks"]==40
 return dict(raw_sha=H.hexdigest(),P=P,B=B,t=t)
def compare(root,arms,seed):
 R={arm:read(root/f"{seed}-{arm}.jsonl")for arm in arms};a=R[arms[0]];same={}
 for arm in arms[1:]:
  b=R[arm];K={k for k in a["P"]if k[0]!="debt"};assert K=={k for k in b["P"]if k[0]!="debt"}and len(K)==54
  fields={f:sum(a["P"][k]["fields"][f]==b["P"][k]["fields"][f]for k in K)for f in FIELDS};assert all(v==54 for v in fields.values())
  phys={k:dict(n=len(a["B"][k]),exact=a["B"][k]==b["B"][k])for k in BASE}
  # Pre-arm native physiology, clocks, source features, projector
  # and forecast match exactly; probe owner digests are per-arm
  # and independently restore-verified, not cross-arm equal.
  assert all(v["exact"]for v in phys.values())
  assert a["t"]["debt"]==b["t"]["debt"]and a["t"]["wake_ready_tick"]==b["t"]["wake_ready_tick"]and a["t"]["phase_ticks"]==b["t"]["phase_ticks"]
  same[arm]=dict(panels=len(K),exact_fields=fields,physical_baseline=phys)
 out={}
 for arm,v in R.items():
  P=v["P"];t=v["t"];K=sorted(k for tag,k in P if tag=="pre")
  pre={k for k in K if P["pre",k]["exact"]};wake={k for k in K if P["post",k]["exact"]};final={k for k in K if P["debt",k]["exact"]}
  assert len(pre)==t["pre_exact"]and len(wake)==t["post_exact"]and len(final)==t["debt_exact"]and len(pre&final)==t["retained"]
  out[arm]=dict(raw_sha=v["raw_sha"],pre=len(pre),wake=len(wake),final=len(final),pre_retained=len(pre&final),pre_lost=sorted(pre-final),pre_recovered=sorted(final-pre),wake_retained=len(wake&final),wake_lost=sorted(wake-final),wake_recovered=sorted(final-wake),physical_ticks=t["physical_ticks"],debt_train_ticks=t["postwake_train_ticks"],debt_status=t["debt_status"],postwake_ticks=t["postwake_physical_ticks"])
 return dict(status="EXACT_MATCHED_Y116_WAKE_COHORT",seed=seed,baseline_parity=same,arms=out,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--seed",type=int,required=True);p.add_argument("--arms",nargs="+",default=("historical_guard","current_guard","debt","sensory"));p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=compare(a.root,a.arms,a.seed)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d)
if __name__=="__main__":main()
