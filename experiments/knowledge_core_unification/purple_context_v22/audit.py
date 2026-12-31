"""Verify actual native transport angle and matched source receipts."""
import argparse,base64,hashlib,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"))
from variant_audit import check_pair,wave_records
from phase import ARMS
def unpack(v):
    b=base64.b64decode(v["b64"],validate=True)
    assert hashlib.sha256(b).hexdigest()==v["sha256"]
    a=np.frombuffer(b,dtype=np.dtype(v["dtype"])).reshape(v["shape"])
    assert a.shape==(64,)and np.isfinite(a).all()
    return a.astype(np.float64)
def verify(path,reference):
    d=json.loads(path.read_text());variant=d["variant"];mode,onset,cont=ARMS[variant]
    assert d["route"]==mode and d["onset_angle"]==onset and d["continuation_angle"]==cont
    rows=[r for w in wave_records(path)for r in w["records"]if r["stage"]=="relation_token_transport"]
    rows += [r for q in d["panels"].values()for z in q for r in z["scoped"]if r["stage"]=="relation_token_transport"]
    n=len(rows);applied=0;angle_error=0.;norm_error=0.;on=0;co=0
    for r in rows:
        a,b=unpack(r["native_mesh"]),unpack(r["transported_mesh"])
        assert r["target_input"]is False and r["source_authority"]is False
        if r["applied"]:
            theta=onset if r["pos"]==0 else cont
            assert r["source_proposal"]and r["angle"]==theta and mode!="off"
            n0,n1=np.linalg.norm(a),np.linalg.norm(b)
            c=float(a@b)/(n0*n1)
            err=abs(c-math.cos(theta));delta=abs(n0-n1)/max(1.,n0)
            assert err<3e-6 and delta<3e-6
            angle_error=max(angle_error,err);norm_error=max(norm_error,delta);applied+=1;on+=r["pos"]==0;co+=r["pos"]>0
        else:assert r["angle"]==0. and np.array_equal(a,b)
    comp=check_pair(path,reference,0)
    comp["transport"]=dict(observed=n,applied=applied,onset=on,continuation=co,max_cos_error=angle_error,max_relative_norm_error=norm_error)
    return comp
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--baseline-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=[]
    for f in a.files:
        d=json.loads(f.read_text());z=verify(f,a.baseline_dir/f"{d['seed']}_context_stock.json");o.append(z)
        q=z["candidate"];r=q["panels"]["A3"];print(q["seed"],q["variant"],r["exact"],r["context_pairs"],z["transport"])
    a.out.write_text(json.dumps(dict(status="PHASE_GAIN_NATIVE_DIAGNOSTIC",release=False,physical_ticks=sum(z["candidate"]["physical_ticks"]for z in o),sll_updates=sum(z["candidate"]["sll_updates"]for z in o),native_free_calls=sum(z["candidate"]["native_free_calls"]for z in o),comparisons=o),indent=2,sort_keys=True,allow_nan=False)+"\n")
