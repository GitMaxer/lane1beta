"""Fixed context frame actual candidate-to-transport receipt audit."""
import argparse,base64,hashlib,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"))
from variant_audit import check_pair,wave_records
def unpack(v):
    b=base64.b64decode(v["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==v["sha256"]
    a=np.frombuffer(b,dtype=np.dtype(v["dtype"])).reshape(v["shape"]);assert a.shape==(64,)and np.isfinite(a).all();return a.astype(np.float64)
def verify(f,baseline):
    d=json.loads(f.read_text());z=check_pair(f,baseline,0);rows=[r for w in wave_records(f)for r in w["records"]]
    rows += [r for q in d["panels"].values()for a in q for r in a["scoped"]]
    prev=None;changed=0;fallback=0;applied=0;total=0;err=0.;norm=0.
    for r in rows:
        stage=r["stage"]
        if stage=="fixed_context_frame":
            assert prev is None and r["source_only"]and r["kind"]==d["variant"].removeprefix("fixed_");prev=r
        elif stage=="relation_token_transport":
            if r["source_proposal"] and d["route"]!="off":
                assert prev is not None and r["source"]==prev["source"]and r["pos"]==prev["pos"]
                assert r["context_sha"]==prev["source_context_sha"]and r["transported_mesh_sha"]==prev["actual_transport_sha"]and r["applied"]==prev["applied"]and r["angle"]==prev["actual_angle"]
                total+=1;changed+=prev["changed"];fallback+=not prev["changed"]
                if not prev["changed"]:assert prev["candidate_residual_sha"]==prev["source_context_sha"]
                a,b=unpack(r["native_mesh"]),unpack(r["transported_mesh"])
                if r["applied"]:
                    n0,n1=np.linalg.norm(a),np.linalg.norm(b);cos=(a@b)/(n0*n1)
                    assert r["angle"]==d["angle"] and abs(cos-math.cos(d["angle"]))<3e-6 and abs(n1-n0)/max(1.,n0)<3e-6
                    applied+=1;err=max(err,abs(cos-math.cos(d["angle"])));norm=max(norm,abs(n1-n0)/max(1.,n0))
                else:assert np.array_equal(a,b)
                prev=None
            else:assert prev is None and not r["applied"]
    assert prev is None and total==changed+fallback
    z["frame"]=dict(joined=total,changed=changed,unchanged_other_context=fallback,applied=applied,max_cos_error=float(err),max_relative_norm_error=float(norm),angle=d["angle"])
    return z
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--baseline-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=[]
    for f in a.files:
        d=json.loads(f.read_text());z=verify(f,a.baseline_dir/f"{d['seed']}_context_stock.json");o.append(z)
        q=z["candidate"];print(q["seed"],q["variant"],q["route"],q["panels"]["A3"]["exact"],q["panels"]["A3"]["context_pairs"],z["frame"])
    a.out.write_text(json.dumps(dict(status="FIXED_CONTEXT_CODE_NATIVE_DIAGNOSTIC",release=False,physical_ticks=sum(z["candidate"]["physical_ticks"]for z in o),native_free_calls=sum(z["candidate"]["native_free_calls"]for z in o),sll_updates=sum(z["candidate"]["sll_updates"]for z in o),comparisons=o),indent=2,sort_keys=True,allow_nan=False)+"\n")
