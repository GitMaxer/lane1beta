"""Joint episode and closure dose, independent source credit comparison."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"))
from variant_audit import check_pair
from audit import check_arm
def verify(path,base):
    d=json.loads(path.read_text());seed=d["seed"];route=d["route"]
    z=check_pair(path,base/f"{seed}_{route}_hard.json",0)
    # P23 joint admission and P26 adaptive have separate fixed controls.
    joint=ROOT/"purple_context_v23/raw"/f"{seed}_{route}_joint.json"
    mature=ROOT/"purple_context_v26/raw"/f"{seed}_{route}_adaptive.json"
    for label,q in (("joint",joint),("mature",mature)):
        if q.exists():
            p=json.loads(q.read_text());a=check_arm(p);assert d["pristine"]==p["pristine"];z[label+"_reference"]=a["panels"]["A3"]
    s=[r for w in d["waves"]for r in w["credit"]if r["pos"]==1]
    assert all(r["stop_dose"]in(.25,1.)and type(r["prefix_joint_qualified"])is bool for r in s)
    assert all(r["stop_dose"]==1. for w in d["waves"]for r in w["credit"]if r["pos"]==0)
    z["stop_policy"]=dict(scored=len(s),quarter=sum(r["stop_dose"]==.25 for r in s),joint=sum(r["prefix_joint_qualified"]for r in s),total_scale=sum(r["stop_dose"]for r in s),applied_norm=sum(r["applied"]for r in s))
    return z
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--baseline-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();o=[]
    for f in a.files:
        z=verify(f,a.baseline_dir);o.append(z);q=z["candidate"];print(q["seed"],q["route"],q["variant"],q["panels"]["A3"]["exact"],z["stop_policy"],q["panels"]["A3"]["context_pairs"])
    a.out.write_text(json.dumps(dict(status="JOINT_CLOSURE_COMBINATION",release=False,physical_ticks=sum(z["candidate"]["physical_ticks"]for z in o),native_free_calls=sum(z["candidate"]["native_free_calls"]for z in o),sll_updates=sum(z["candidate"]["sll_updates"]for z in o),comparisons=o),separators=(",",":"),sort_keys=True,allow_nan=False)+"\n")
