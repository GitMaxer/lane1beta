#!/usr/bin/env python3
"""V92 independent stronger visual corruption, apply frozen V84 without tuning."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_nmnist_soft_transfer import run
from ziwago.research.visual_selective_gate import paired,Policy,evaluate
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--classifier",type=Path,required=True);q.add_argument("--prior",type=Path,required=True,action="append");q.add_argument("--policy",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);pc=json.loads(a.classifier.read_text())
    if pc["asset_hashes"]!=m:raise ValueError("archive mismatch")
    ex={r["name"] for r in pc["inventory"]+pc["exclusions"] if r["split"]=="Train"};hashes={r["sha256"] for r in pc["inventory"]+pc["exclusions"]}
    for p in a.prior:
        z=json.loads(p.read_text())
        if z["asset_hashes"]!=m:raise ValueError("archive mismatch")
        ex.update(x["index"] for x in z["inventory"]);hashes.update(x.get("recording_sha256",x.get("sha256")) for x in z["inventory"])
    p=Policy(**json.loads(a.policy.read_text())["policy"])
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[];rows=[]
    for seed,ss in ((1871,20270129),(1873,20270130)):
        r=run(a.assets,ex,seed,ss,hashes,stored_n=40,novel_n=20,gain_amplitude=.2,drop_count=4);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_source_ticks"],flush=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    pair=paired(rows);metrics={"V84_frozen":evaluate(p,pair),"V54_prior":evaluate(Policy("soft2",.3,.1),pair),"strict":evaluate(Policy("strict",.7,.2),pair)}
    s=dict(policy=vars(p),gain_amplitude=.2,drop_count=4,metrics=metrics,actual_source_ticks=sum(r["actual_source_ticks"] for r in runs),actual_writes=sum(r["actual_dht_stored"] for r in runs),actual_events=sum(r["actual_event_presentations"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
