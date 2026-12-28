#!/usr/bin/env python3
"""V49 calibrate on V48 only, test three untouched actual native panels."""
from __future__ import annotations
import argparse,json,sys
from dataclasses import asdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest
from tools.probes.deep_research_v_shd_temporal_robustness import previous_inventory
from tools.probes.deep_research_v_shd_multimodal_identity import run
from ziwago.research.dht_selective_identity import Policy,observations,evaluate,fit

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--prior",type=Path,action="append",required=True);p.add_argument("--calibration",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex=previous_inventory(a.prior,m)["train"]
    cal_rows=[json.loads(line) for line in a.calibration.read_text().splitlines()]
    cal=observations(cal_rows)
    if not {i for _,i,_ in cal}<=ex:raise ValueError("calibration samples not excluded")
    (policy,cal_metrics),grid=fit(cal)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    # Freeze fitted policy BEFORE any new data is presented.
    (d/"calibration.json").write_text(json.dumps(dict(policy=asdict(policy),calibration=cal_metrics,grid=[dict(policy=asdict(p),metrics=r) for p,r in grid]),indent=2,allow_nan=False)+"\n")
    runs=[];rows=[]
    for seed,ss in ((1129,20270107),(1151,20270108),(1153,20270109)):
        r=run(a.assets,ex,seed,ss);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r)
    test=observations(rows)
    if {i for _,i,_ in test}&{i for _,i,_ in cal}:raise RuntimeError("calibration leakage")
    metrics=dict(calibrated=evaluate(policy,test),fixed_margin=evaluate(Policy("full",0.,.025),test),no_threshold=evaluate(Policy("full",0.,0.),test))
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    (d/"summary.json").write_text(json.dumps(dict(policy=asdict(policy),calibration=cal_metrics,metrics=metrics,runs=[{k:v for k,v in r.items() if k!="inventory"} for r in runs]),indent=2,allow_nan=False)+"\n")
    print(asdict(policy),cal_metrics,metrics)
if __name__=="__main__":main()
