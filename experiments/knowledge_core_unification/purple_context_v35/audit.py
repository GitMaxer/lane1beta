"""Actual restored self-leverage vs own-state norm dose."""
import argparse,json,sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
from variant_audit import check_pair
def verify(f,base):
    d=json.loads(f.read_text());z=check_pair(f,base/f"{d['seed']}_{d['route']}_stock.json",1)
    c=[r for w in d["waves"]for r in w["credit"]if r["manifold"]["applied"]]
    if d["variant"].endswith("_true"):assert all(abs(r["leverage"]-1.)<3e-6 for r in c)
    assert all(r["norm_ratio"]<=1.500003 for r in c)
    z["compensation"]=dict(applied=len(c),mean_norm_ratio=statistics.mean(r["norm_ratio"]for r in c)if c else None,mean_leverage=statistics.mean(r["leverage"]for r in c)if c else None,max_angle=max((r["manifold"]["actual_update_angle"]for r in c),default=0.))
    return z
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--baseline-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();o=[]
    for f in a.files:
        z=verify(f,a.baseline_dir);o.append(z);q=z["candidate"];print(q["seed"],q["variant"],q["panels"]["A3"]["exact"],q["panels"]["A3"]["context_pairs"],z["compensation"])
    a.out.write_text(json.dumps(dict(status="SELF_LEVERAGE_COMPENSATION",release=False,physical_ticks=sum(z["candidate"]["physical_ticks"]for z in o),native_free_calls=sum(z["candidate"]["native_free_calls"]for z in o),sll_updates=sum(z["candidate"]["sll_updates"]for z in o),comparisons=o),separators=(",",":"),sort_keys=True,allow_nan=False)+"\n")
