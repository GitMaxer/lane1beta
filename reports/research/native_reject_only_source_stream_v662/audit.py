"""Exact streaming decision on historical actual V657 whole-prompt receipts."""
import json,sys
from pathlib import Path
import torch
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parents[2]))
from tools.probes.deep_research.native_reject_only_source_stream import SourceRejectStream
src=base.parent/"native_source_state_admission_v657"
def analyze(p):
    d=json.loads(p.read_text());r=d["coupled_arms"]["slab_1"]
    out={}
    for name,m in r["state_admission_candidates"].items():
        rc=m["post_trace"]["receipts"]
        order=tuple(z["key"] for z in rc)
        t=lambda x:torch.tensor(x,dtype=torch.float64)
        pk=tuple(map(tuple,m["pre_keys"]));tk=tuple(map(tuple,m["post_keys"]))
        x=t(m["post_content"]);y=t(m["post_role"])
        gate=SourceRejectStream(order,pk,t(m["pre_content"]),t(m["pre_role"]),eos_token=50256)
        ticks=0
        for j in rc:
            k=j["key"];mask=torch.tensor([a[0]==k for a in tk]);z=gate.observe_whole_prompt(k,tuple(a for a in tk if a[0]==k),x[mask],y[mask])
            ticks+=j["physical_ticks"]
            if z["status"]=="rejected":break
        if gate.status()["admitted"]!=m["gate"]["admitted"]:raise ValueError("stream/full actual receipt decision divergence")
        out[name]=dict(outcome=gate.status(),actual_capture_ticks=m["post_trace"]["capture_ticks"],
                       counterfactual_capture_ticks=ticks,full_gate_admitted=m["gate"]["admitted"])
    return dict(seed=d["seed"],actual_receipts=True,independent_native_early_stop_run=False,
                candidates=out,full=sum(x["actual_capture_ticks"] for x in out.values()),
                hypothetical=sum(x["counterfactual_capture_ticks"] for x in out.values()))
if __name__=="__main__":print(json.dumps({p.stem:analyze(p) for p in sorted(src.glob("seed-*.json"))},indent=2))
