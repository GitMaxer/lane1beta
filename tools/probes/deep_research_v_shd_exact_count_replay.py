#!/usr/bin/env python3
"""V196 matched actual re-acquisition and exact count-backed class replay."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,event_bins,split_indices,DIM,BINS
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from tools.probes.deep_research_v_shd_local_resource_soma import simulate
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
from ziwago.research.onebit_replay import OneBitReplay
from ziwago.research.exact_count_replay import ExactCountReplay
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,prior_run,seed):
    g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);w=torch.cat((e,(e+e[torch.randperm(DIM,generator=g)])*.5));data={};inv=[];spikes=0;ticks=0
    import h5py
    with h5py.File(path/"shd_train.h5","r") as tr,h5py.File(path/"shd_test.h5","r") as te:
        tr_s=set(map(int,tr["extra/speaker"][:]));te_s=set(map(int,te["extra/speaker"][:]))-tr_s
        for split,f,allowed,quota in (("train",tr,tr_s,4),("test",te,te_s,2)):
            expected={r["index"]:r for r in prior_run["inventory"] if r["split"]==split};ids=list(expected);rows=[]
            for i in ids:
                x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
                if cropped:raise RuntimeError("cropped input")
                ftr,_,s=simulate(seed,x,torch.ones(DIM),w,False);spikes+=s;ticks+=len(x);label=int(f["labels"][i])
                if data_sha256(ftr)!=expected[i]["native_feature_sha256"] or data_sha256(x)!=expected[i]["input_sha256"]:raise RuntimeError("matched actual reacquisition mismatch")
                inv.append(dict(index=int(i),split=split,label=label,speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(x),native_feature_sha256=data_sha256(ftr),spikes=s));rows.append((int(i),label,ftr))
            data[split]=rows
    tr=data["train"];te=data["test"];labels=torch.tensor([r[1] for r in tr]);tl=torch.tensor([r[1] for r in te]);y=torch.nn.functional.one_hot(labels,20).float();ty=torch.nn.functional.one_hot(tl,20).float();x=torch.stack([r[2] for r in tr]);tx=torch.stack([r[2] for r in te]);old=labels<10;new=~old;rows=[];details={}
    for mode,sl in (("combined",slice(None)),("rate",slice(2*DIM,None))):
        xx=x[:,sl];tt=tx[:,sl];a=OneBitReplay(xx[old],32);z=a.restore(a.source_sha256,a.archive_sha256)
        rate=x[old,2*DIM:];c=ExactCountReplay(rate,BINS//2);decoded=c.restore(c.source_sha256,c.archive_sha256)
        if mode=="combined":
            exact=torch.cat((x[old,:2*DIM],decoded),dim=1);mixed=torch.cat((x[old,:2*DIM].half().float(),decoded),dim=1)
            raw_resource_bytes=x[old,:2*DIM].numel()*4;half_resource_bytes=raw_resource_bytes//2
        else:exact=mixed=decoded;raw_resource_bytes=half_resource_bytes=0
        if not torch.equal(exact,xx[old]):raise RuntimeError("exact count native replay mismatch")
        details[mode]=dict(onebit=a.report(),count=c.report(),raw_resource_bytes=raw_resource_bytes,half_resource_bytes=half_resource_bytes,exact_total_payload=raw_resource_bytes+c.report()["packed_payload_bytes"],mixed_total_payload=half_resource_bytes+c.report()["packed_payload_bytes"])
        variants={"exact_replay":(xx,y),"onebit_replay":(torch.cat((z,xx[new])),torch.cat((y[old],y[new]))),"count_exact":(torch.cat((exact,xx[new])),torch.cat((y[old],y[new]))),"count_half_resource":(torch.cat((mixed,xx[new])),torch.cat((y[old],y[new])))}
        for arm,(a,b) in variants.items():
            rw=fit(a,b);p=scores(tt,rw)
            for (i,label,_),v in zip(te,p,strict=True):rows.append(dict(seed=seed,index=i,label=label,group="old" if label<10 else "new",arm=arm,encoding=mode,prediction=int(v.argmax()),correct=int(v.argmax())==label))
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_spikes=spikes,details=details,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);prior=json.loads(a.matched_inventory.read_text());runs=[];rows=[]
    if prior["asset_hashes"]!=m:raise ValueError("matched source manifest mismatch")
    for p in prior["runs"]:
        seed=p["seed"];r=run(a.assets,p,seed);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_native_ticks"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,matched_source=str(a.matched_inventory),repeat_source_intentional=True,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for arm in ("exact_replay","onebit_replay","count_exact","count_half_resource"):
        for mode in ("combined","rate"):
            for group in ("old","new"):
                v=[r for r in rows if (r["arm"],r["encoding"],r["group"])==(arm,mode,group)];metrics[f"{arm}:{mode}:{group}"]=dict(n=len(v),correct=sum(r["correct"] for r in v))
    s=dict(metrics=metrics,details=[r["details"] for r in runs],actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
