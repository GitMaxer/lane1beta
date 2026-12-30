"""Recompute the preregistered primary and separately label S1 compact storage."""
import argparse,json
from pathlib import Path
import numpy as np
from fiber import Source,Trace,T,W,GOAL_T,need,pin
from experiment import verify
from compression import storage_diagnostic,consolidated_cells

def source_baseline(case):
    src=Source.decode(case["source"])
    rng=np.random.default_rng(case["seed"]*31+src.tokens[0])
    base=rng.uniform(.44,.56,(T,W))
    base[:GOAL_T]+=.04*src.q/np.max(np.abs(src.q))
    base[GOAL_T:]=.50
    for name,r in case["arms"].items():
        t=Trace.decode(r)
        expected=(base+t.action).astype(np.float32).astype(np.float64)
        need(np.array_equal(t.layer("input"),expected),"source-derived exact sensory baseline: "+name)
    return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    raw=json.loads(a.raw.read_text())
    primary=verify(raw)
    checks=sum(source_baseline(c) for c in raw["cases"])
    storage=storage_diagnostic(raw,primary)
    rr=storage["results"]
    tests=[t for r in rr for t in r["tests"]]
    report={"scope":"offline independent arithmetic replay; not physical rerun",
            "source_baselines_verified":checks,"primary":primary,"storage":storage,
            "compact_shadow":consolidated_cells(primary,storage),
            "compression_summary":{"charts":len(rr),"dense_f32_bytes":sum(r["dense_f32_bytes"] for r in rr),
             "compact_binary_bytes":sum(r["binary_bytes"] for r in rr),"compact_json_bytes":sum(r["json_bytes"] for r in rr),
             "max_ray_error":max(r["max_ray_error"] for r in rr),
             "primary_permits":sum(t["primary_permit"] for t in tests),
             "retained":sum(t["model_permit_retained"] for t in tests)}}
    a.out.write_text(json.dumps(report,separators=(",",":"),allow_nan=False))
    print("SOURCE BASELINES",checks)
    print("PRIMARY",json.dumps(primary["summary"],indent=2))
    print("SHADOW",json.dumps(primary["ledger"],indent=2))
    print("S1",json.dumps(report["compression_summary"],indent=2))
    print("COMPACT SHADOW CELLS",len(report["compact_shadow"]["cells"]))
if __name__=="__main__":main()
