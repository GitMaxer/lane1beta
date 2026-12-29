"""Verify actual native replay, report detached geometry only."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"))
from variant_audit import check_pair
from geometry import measure
def verify(f,baseline):
    d=json.loads(f.read_text());c=check_pair(f,baseline,3)
    assert all(c["actual_panel_receipts_equal"].values()),"standard actual native panels must be exact"
    z=c["candidate"];x=d["native_train_panel"];reads=d["actual_first_reads"]
    q=d["panels"]["A3"]+x
    assert len(x)==24 and len(q)==len(reads)==40 and all(a["key"]==b["key"] and a["ranks"][0]["feature_sha256"]==b["read_sha"] and a["ranks"][0]["score_f32_sha256"]==b["score_sha"]for a,b in zip(q,reads))
    c["geometry"]=measure(reads)
    c["additional_train_ticks"]=sum(a["clock"]for a in x);c["additional_train_calls"]=len(x)
    c["total_ticks"]=z["physical_ticks"]+c["additional_train_ticks"];c["total_calls"]=z["native_free_calls"]+c["additional_train_calls"]
    return c
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--baseline-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=[]
    for f in a.files:
        d=json.loads(f.read_text());z=verify(f,a.baseline_dir/f"{d['seed']}_{d['route']}_{d['credit']}.json");o.append(z);print(d["seed"],d["route"],d["credit"],z["geometry"])
    a.out.write_text(json.dumps(dict(status="ACTUAL_FIRST_READ_DETACHED_GEOMETRY",release=False,physical_ticks=sum(z["total_ticks"]for z in o),native_free_calls=sum(z["total_calls"]for z in o),sll_updates=sum(z["candidate"]["sll_updates"]for z in o),comparisons=o),indent=2,sort_keys=True,allow_nan=False)+"\n")
