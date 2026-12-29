"""Actual source-order receipt and matched native reference comparison."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
from variant_audit import check_pair
def verify(d):
    for i,w in enumerate(d["waves"],1):
        ids=w["actual"]["lessons"];ctx=[s.split("-")[1]for s in ids]
        assert len(ids)==len(set(ids))==24 and ctx.count("0")==ctx.count("1")==12
        assert all(a!=b for a,b in zip(ctx,ctx[1:])) and ctx[0]==("0"if i%2 else"1")
        assert all(z["source"]==sid for z,sid in zip(w["traces"],ids))
        assert w["actual"]["physical_ticks"]==240
    return True
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--baseline-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=[]
    for f in a.files:
        d=json.loads(f.read_text());assert verify(d)
        z=check_pair(f,a.baseline_dir/f"{d['seed']}_{d['route']}_stock.json",0);o.append(z)
        print(d["seed"],d["route"],"stock",z["reference"]["final"]["exact"],"interleave",z["candidate"]["panels"]["A3"]["exact"])
    a.out.write_text(json.dumps(dict(status="FIXED_CONTEXT_INTERLEAVE",release=False,physical_ticks=sum(z["candidate"]["physical_ticks"]for z in o),native_free_calls=sum(z["candidate"]["native_free_calls"]for z in o),sll_updates=sum(z["candidate"]["sll_updates"]for z in o),comparisons=o),separators=(",",":"),sort_keys=True,allow_nan=False)+"\n")
