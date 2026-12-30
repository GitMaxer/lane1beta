"""One-parameter recovery design based on real NREM effective-load receipt."""
import argparse,json,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("baseline",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
r=json.load(a.baseline.open());assert r["status"]=="INDEPENDENT_Y27_GATE_AUDIT_PASS"and r["seed"]==3461 and r["final_phase"]=="nrem"and r["actual_callbacks"]==4
load=max(r["last1024_effective_load"]);target=.85;burn=.0002;tau=6000;stock=3.
recovery=burn*load*target/(1-target)*tau
assert stock<recovery<=12
d=dict(baseline_raw_sha256=r["raw_sha256"],baseline_seed=r["seed"],max_mean_nrem_load=load,target_atp=target,default_recovery=stock,calibrated_recovery=recovery,default_stationary_atp=(stock/tau)/(stock/tau+burn*load),changes_only="sleep_recovery_multiplier",execution_permitted=False)
with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
print(d)
