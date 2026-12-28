#!/usr/bin/env python3
"""V107 clock-consensus retrospective training panel and independent actual reserve."""
from __future__ import annotations
import argparse,json,sys
from dataclasses import asdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest as vision_manifest
from tools.probes.deep_research_v_shd_native_memory import manifest as sound_manifest
from tools.probes.deep_research_v_shd_temporal_robustness import previous_inventory
from tools.probes.deep_research_v_novel_evidence_clock import run
from ziwago.research.anchor_clock_consensus import matched,fit,evaluate,Policy
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--vision",type=Path,required=True);q.add_argument("--sound",type=Path,required=True);q.add_argument("--classifier",type=Path,required=True);q.add_argument("--visual-prior",type=Path,action="append",required=True);q.add_argument("--sound-prior",type=Path,action="append",required=True);q.add_argument("--prior-idle",type=Path,required=True);q.add_argument("--prior-cross",type=Path,action="append",required=True);q.add_argument("--calibration",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m={"vision":vision_manifest(a.vision),"sound":sound_manifest(a.sound)};pc=json.loads(a.classifier.read_text())
    if pc["asset_hashes"]!=m["vision"]:raise ValueError("archive mismatch")
    v_ex={r["name"] for r in pc["inventory"]+pc["exclusions"] if r["split"]=="Train"};hashes={r["sha256"] for r in pc["inventory"]+pc["exclusions"]}
    for p in a.visual_prior:
        z=json.loads(p.read_text())
        if z["asset_hashes"]!=m["vision"]:raise ValueError("archive mismatch")
        v_ex.update(x["index"] for x in z["inventory"]);hashes.update(x.get("recording_sha256",x.get("sha256")) for x in z["inventory"])
    s_ex=previous_inventory(a.sound_prior,m["sound"])["train"]
    idle=json.loads(a.prior_idle.read_text())
    if idle["asset_hashes"]["shd"]!=m["sound"]:raise ValueError("archive mismatch")
    s_ex.update(x["index"] for x in idle["rows"] if x["source"]=="shd_train")
    for p in a.prior_cross:
        cross=json.loads(p.read_text())
        if cross["asset_hashes"]!=m:raise ValueError("cross-modal archive mismatch")
        v_ex.update(x["index"] for x in cross["inventory"] if x["modality"]=="vision")
        hashes.update(x["sha256"] for x in cross["inventory"] if x["modality"]=="vision")
        s_ex.update(x["index"] for x in cross["inventory"] if x["modality"]=="sound")
    cal=matched([json.loads(x) for x in a.calibration.open()]);(policy,met),ng=fit(cal)
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    (out/"frozen.json").write_text(json.dumps(dict(policy=asdict(policy),calibration=met,grid=ng),indent=2,allow_nan=False)+"\n")
    runs=[];rows=[]
    for mod,path,ex,seeds in (("vision",a.vision,v_ex,(2083,2087)),("sound",a.sound,s_ex,(2089,2099))):
        for seed in seeds:
            r=run(mod,path,ex,hashes,seed);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r);print(mod,seed,r["actual_source_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,runs=runs,inventory=[x|{"modality":r["modality"],"seed":r["seed"]} for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    reserve=matched(rows);metrics={"frozen":evaluate(policy,reserve),"overlap_prior":evaluate(Policy("overlap",.4,.1),reserve),"novel_prior":evaluate(Policy("novel_overlap",.4,.1),reserve),"cusum_prior":evaluate(Policy("cusum",.4,.1),reserve)}
    s=dict(policy=asdict(policy),grid=ng,calibration=met,reserve=metrics,actual_source_ticks=sum(r["actual_source_ticks"] for r in runs),actual_dht_writes=sum(r["actual_dht_writes"] for r in runs),release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
