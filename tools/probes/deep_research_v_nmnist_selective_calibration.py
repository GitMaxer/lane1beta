#!/usr/bin/env python3
"""V84 independent actual visual identity calibration/reserve, no default change."""
from __future__ import annotations
import argparse,json,sys
from dataclasses import asdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_nmnist_soft_transfer import run
from ziwago.research.visual_selective_gate import paired,fit,evaluate,Policy

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--prior-classifier",type=Path,required=True);p.add_argument("--prior-identity",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);pc=json.loads(a.prior_classifier.read_text());pi=json.loads(a.prior_identity.read_text())
    if pc["asset_hashes"]!=m or pi["asset_hashes"]!=m:raise ValueError("archive mismatch")
    ex={r["name"] for r in pc["inventory"]+pc["exclusions"] if r["split"]=="Train"}|{r["index"] for r in pi["inventory"]}
    hashes={r["sha256"] for r in pc["inventory"]+pc["exclusions"]}|{r["recording_sha256"] for r in pi["inventory"]}
    runs=[];parts={"calibration":[],"reserve":[]}
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    for part,seed,ss in (("calibration",1753,20270125),("calibration",1759,20270126),("reserve",1777,20270127),("reserve",1783,20270128)):
        r=run(a.assets,ex,seed,ss,hashes,stored_n=40,novel_n=20);ex.update(x["index"] for x in r["inventory"]);parts[part].extend(r.pop("rows"));r["part"]=part;runs.append(r)
        print(part,seed,r["actual_source_ticks"],flush=True)
        if seed==1759:
            (pol,met),ng=fit(paired(parts["calibration"]));(d/"frozen.json").write_text(json.dumps(dict(policy=asdict(pol),metrics=met,grid=ng),indent=2,allow_nan=False)+"\n")
    for part,rows in parts.items():
        with (d/(part+".jsonl")).open("w") as f:
            for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,runs=runs,inventory=[x|{"partition":r["part"],"seed":r["seed"]} for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    metrics={part:{"frozen":evaluate(pol,paired(rows)),"prior_V54":evaluate(Policy("soft2",.3,.1),paired(rows)),"strict_agree":evaluate(Policy("strict",.7,.2),paired(rows))} for part,rows in parts.items()}
    result=dict(policy=asdict(pol),grid=ng,metrics=metrics,actual_source_ticks=sum(r["actual_source_ticks"] for r in runs),actual_writes=sum(r["actual_dht_stored"] for r in runs),event_presentations=sum(r["actual_event_presentations"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");print(result)
if __name__=="__main__":main()
