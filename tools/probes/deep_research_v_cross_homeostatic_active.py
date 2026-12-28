#!/usr/bin/env python3
"""V67 calibrate drive regime on fixed native pools; test fresh cross-HO."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_cross_homeostatic import run,ARMS,TRAIN_WINDOWS

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    calibration=[]
    for level in (.35,.6,1.0):
        for rec in (1.,2.5):
            rr=[run(seed,"fixed",False,drive=level,rec_scale=rec,train_windows=10,test_windows=0) for seed in (1517,1523)]
            tail=[x for r in rr for x in r["rows"] if x["window"]>=6]
            calibration.append(dict(drive=level,rec_scale=rec,error=sum(x["rate_error"] for x in tail)/len(tail),
                mean_e=sum(x["e_rate"] for x in tail)/len(tail),mean_i=sum(x["i_rate"] for x in tail)/len(tail),
                actual_pool_steps=sum(r["native_pool_steps"] for r in rr),actual_syn_ticks=sum(r["native_synaptic_ticks"] for r in rr),rows=tail))
    best=min(calibration,key=lambda r:(r["error"],r["drive"],r["rec_scale"]))
    (d/"calibration.json").write_text(json.dumps(dict(grid=calibration,selected={k:v for k,v in best.items() if k!="rows"}),indent=2,allow_nan=False)+"\n")
    runs=[run(seed,arm,m,drive=best["drive"],test_drive=best["drive"]*1.5,rec_scale=best["rec_scale"]) for seed in (1531,1543,1549) for m in (False,True) for arm in ARMS]
    rows=[r for s in runs for r in s.pop("rows")];metrics={}
    for m in (False,True):
        for arm in ARMS:
            for phase in ("train_tail","drive_shift","silence"):
                v=[r for r in rows if r["mismatch"]==m and r["arm"]==arm and (r["phase"]==phase or phase=="train_tail" and r["phase"]=="train" and r["window"]>=TRAIN_WINDOWS-6)]
                metrics[f"{m}:{arm}:{phase}"]=dict(n=len(v),mean_e=sum(r["e_rate"] for r in v)/len(v),mean_i=sum(r["i_rate"] for r in v)/len(v),mean_error=sum(r["rate_error"] for r in v)/len(v),silent_windows=sum(r["e_spikes"]+r["i_spikes"]==0 for r in v))
    (d/"summary.json").write_text(json.dumps(dict(selected={k:v for k,v in best.items() if k!="rows"},metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("native_pool_steps","native_synaptic_ticks","updates")},calibration_counts=dict(pool_steps=sum(r["actual_pool_steps"] for r in calibration),syn_ticks=sum(r["actual_syn_ticks"] for r in calibration))),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    print(best["drive"],best["rec_scale"],metrics)
if __name__=="__main__":main()
