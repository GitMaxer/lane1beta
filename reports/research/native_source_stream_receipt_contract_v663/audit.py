"""Archived V657 receipt contract and reject-only parity. Not live auth."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import torch

base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parents[2]))
from tools.probes.deep_research.native_source_stream_receipt_contract import ReceiptQualifiedSourceStream

v657=base.parent/"native_source_state_admission_v657"
spec=importlib.util.spec_from_file_location("verify_v657",v657/"verify_results.py")
verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)

def analyze(path):
    qualified=verifier.verify(path)
    d=json.loads(path.read_text())
    r=d["coupled_arms"]["slab_1"]
    pre=r["post_AB_current_trace"]
    report={}
    t=lambda v:torch.tensor(v,dtype=torch.float64)
    mutations={
        "foreign_source":lambda r:r.update(source_record_sha256="b"*64),
        "truncated_position":lambda r:r["positions"].pop(),
        "wrong_target":lambda r:r["positions"][0].update(target=-1),
        "foreign_split":lambda r:r.update(split="test"),
    }
    for name,m in r["state_admission_candidates"].items():
        gate=lambda:ReceiptQualifiedSourceStream(pre["receipts"],tuple(map(tuple,m["pre_keys"])),t(m["pre_content"]),t(m["pre_role"]),eos_token=50256)
        g=gate();ticks=0
        post=m["post_trace"];tk=tuple(map(tuple,m["post_keys"]))
        x=t(m["post_content"]);y=t(m["post_role"])
        controls={}
        first=post["receipts"][0]
        mask=torch.tensor([k[0]==first["key"] for k in tk],dtype=torch.bool)
        keys=tuple(k for k in tk if k[0]==first["key"])
        for label,mutate in mutations.items():
            corrupt=copy.deepcopy(first);mutate(corrupt);control=gate()
            try:control.observe(corrupt,keys,x[mask],y[mask])
            except ValueError:controls[label]=control.status()["observed_prompts"]==0 and control.status()["status"]=="pending"
            else:controls[label]=False
        if not all(controls.values()):raise ValueError("invalid real receipt advanced stream")
        for receipt in post["receipts"]:
            k=receipt["key"];mask=torch.tensor([v[0]==k for v in tk],dtype=torch.bool)
            z=g.observe(receipt,tuple(v for v in tk if v[0]==k),x[mask],y[mask])
            ticks+=receipt["physical_ticks"]
            if z["status"]=="rejected":break
        if g.status()["admitted"]!=m["gate"]["admitted"]:raise ValueError("qualified stream/full gate mismatch")
        if g.status()["admitted"]:pre=post
        report[name]=dict(gate=g.status(),counterfactual_capture_ticks=ticks,actual_capture_ticks=post["capture_ticks"],mutation_controls=controls)
    return dict(seed=d["seed"],historical_full_verifier_status=qualified["status"],candidates=report,
                native_owner_pins_per_prompt=False,native_early_stop_run=False,
                full=sum(v["actual_capture_ticks"] for v in report.values()),
                hypothetical=sum(v["counterfactual_capture_ticks"] for v in report.values()))
if __name__=="__main__":
 print(json.dumps({p.stem:analyze(p) for p in sorted(v657.glob("seed-*.json"))},indent=2))
