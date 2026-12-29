"""Verify actual native mesh-vector encoder gate and matched exposure."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
from variant_audit import check_pair,wave_records
def verify(f,base):
    d=json.loads(f.read_text());z=check_pair(f,base/f"{d['seed']}_{d['route']}_stock.json",1)
    records=[];policy=d["variant"].removeprefix("encoder_")
    for w in wave_records(f):
        i=w["wave"]
        for q in w["records"]:
            if q["stage"]!="writer":continue
            r=q["receipt"]
            if i>1:
                assert r["mode"]==policy
                blocked=policy=="freeze" or r["role"]=="STOP"
                if blocked:assert r["actual_applied_norm"]==0. and r["matrix_before"]==r["matrix_after"]
                records.append((blocked,r["scored"],r["actual_applied_norm"],r["role"]))
    z["encoder_gate"]=dict(total=len(records),blocked_positions=sum(r[0]for r in records),blocked_scored=sum(r[0]and r[1]for r in records),actual_blocked_norm=sum(r[2]for r in records if r[0]),actual_open_norm=sum(r[2]for r in records if not r[0]))
    return z
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--baseline-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();o=[]
    for f in a.files:
        z=verify(f,a.baseline_dir);o.append(z);q=z["candidate"];print(q["seed"],q["route"],q["variant"],q["panels"]["A3"]["exact"],q["panels"]["A3"]["context_pairs"],z["encoder_gate"])
    a.out.write_text(json.dumps(dict(status="ACTUAL_MESH_ENCODER_PLASTICITY_DIAGNOSTIC",release=False,physical_ticks=sum(z["candidate"]["physical_ticks"]for z in o),native_free_calls=sum(z["candidate"]["native_free_calls"]for z in o),sll_updates=sum(z["candidate"]["sll_updates"]for z in o),comparisons=o),separators=(",",":"),sort_keys=True,allow_nan=False)+"\n")
