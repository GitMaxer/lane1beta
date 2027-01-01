"""Exact balanced variable dose from actual current native source observations."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y138"),str(ROOT/"y137")]
from global_select import optimize
from current_select import run
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("proof",type=Path);p.add_argument("--receipt",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();R=[]
 def calc(*z):
  for q in range(1,7):
   d=optimize(*z,quota=q);R.append(d)
 res=run(a.raw,json.loads(a.proof.read_text()),a.receipt,panel_capture=calc)
 assert len(R)==6
 candidates=[dict(quota=0,optimum=[],optimum_metrics=dict(utility_gain=0.,floor_losses=0,positive_crossings=0))]+R
 best=min(candidates,key=lambda d:(-d["optimum_metrics"]["utility_gain"],d["quota"]))
 out=dict(status="EXACT_BALANCED_ACTUAL_CURRENT_SOURCE_VARIABLE_DOSE_FRONTIER",seed=res["seed"],raw_sha256=res["raw_sha256"],quotas=R,selected_quota=best["quota"],selected_source_subset=best["optimum"],selected_metrics=best["optimum_metrics"],initial_abstention_gain=0.,execution_permitted=False)
 with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
 print(out["seed"],"selected",out["selected_quota"],out["selected_metrics"],[(q["quota"],q["subsets"],q["full_evaluated"],q["optimum_metrics"])for q in R])
if __name__=="__main__":main()
