"""Matched independent interleave/closure references and actual schedule."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"))
from variant_audit import check_pair
from audit import check_arm
def verify(f,base):
    d=json.loads(f.read_text());z=check_pair(f,base/f"{d['seed']}_{d['route']}_stock.json",0)
    for i,w in enumerate(d["waves"],1):
        ctx=[s.split("-")[1]for s in w["actual"]["lessons"]];assert len(ctx)==24 and all(a!=b for a,b in zip(ctx,ctx[1:]))
        assert ctx[0]==("0"if i%2 else"1")
    for wave,ref in ((30,"interleave"),(26,"adaptive")):
        p=ROOT/f"purple_context_v{wave}/raw"/f"{d['seed']}_{d['route']}_{ref}.json"
        if p.exists():z[ref+"_reference"]=check_arm(json.loads(p.read_text()))["panels"]["A3"]
    s=[r for w in d["waves"]for r in w["credit"]if r["pos"]==1]
    assert all(r["stop_dose"]in(.25,1.)for r in s)
    z["stop_policy"]=dict(scored=len(s),quarter=sum(r["stop_dose"]==.25 for r in s),joint=sum(r["prefix_joint_qualified"]for r in s),total_scale=sum(r["stop_dose"]for r in s))
    return z
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--baseline-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();o=[]
    for f in a.files:
        z=verify(f,a.baseline_dir);o.append(z);q=z["candidate"];print(q["seed"],q["variant"],q["panels"]["A3"]["exact"],q["panels"]["A3"]["context_pairs"],z["stop_policy"])
    a.out.write_text(json.dumps(dict(status="INTERLEAVE_CLOSURE_COMBINATION",release=False,physical_ticks=sum(z["candidate"]["physical_ticks"]for z in o),native_free_calls=sum(z["candidate"]["native_free_calls"]for z in o),sll_updates=sum(z["candidate"]["sll_updates"]for z in o),comparisons=o),separators=(",",":"),sort_keys=True,allow_nan=False)+"\n")
