"""Exact pre-treatment baseline parity and outcome contrast across Y116/Y122."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y116"))
from compare_cohort import read,BASE,FIELDS
def compare(paths):
 R=[read(p)for p in paths];a=R[0];seed=a["t"]["seed"];K={k for k in a["P"]if k[0]!="debt"};assert len(K)==54
 O={};same={}
 for r in R:
  t=r["t"];P=r["P"];arm=t["arm"];assert t["seed"]==seed and arm not in O and t["postwake_physical_ticks"]==40
  assert K=={k for k in P if k[0]!="debt"}
  exact={f:sum(a["P"][k]["fields"][f]==P[k]["fields"][f]for k in K)for f in FIELDS}
  phys={k:dict(n=len(a["B"][k]),exact=a["B"][k]==r["B"][k])for k in BASE}
  assert all(v==54 for v in exact.values())and all(v["exact"]for v in phys.values())
  assert t["debt"]==a["t"]["debt"]and t["wake_ready_tick"]==a["t"]["wake_ready_tick"]and t["phase_ticks"]==a["t"]["phase_ticks"]
  keys=sorted(k for tag,k in P if tag=="pre")
  pre={k for k in keys if P["pre",k]["exact"]};wake={k for k in keys if P["post",k]["exact"]};final={k for k in keys if P["debt",k]["exact"]}
  assert len(pre)==t["pre_exact"] and len(wake)==t["post_exact"]and len(final)==t["debt_exact"]and len(pre&final)==t["retained"]
  O[arm]=dict(raw_sha=r["raw_sha"],pre=len(pre),wake=len(wake),final=len(final),pre_retained=len(pre&final),wake_retained=len(wake&final),wake_lost=sorted(wake-final),wake_recovered=sorted(final-wake),physical_ticks=t["physical_ticks"],debt_train_ticks=t["postwake_train_ticks"],postwake_ticks=t["postwake_physical_ticks"],actual_debt=t["debt"])
  same[arm]=dict(fields=exact,baseline=phys)
 assert "local_guard"in O and "debt"in O
 return dict(status="EXACT_MATCHED_Y122_LOCAL_DEBT_COUNTERFACTUAL",seed=seed,arms=O,baseline_parity=same,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=compare(a.raw)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d)
if __name__=="__main__":main()
