#!/usr/bin/env python3
"""V195 real native latent feature class-incremental replay with one-bit archive."""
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
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,ex,seed):
    g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);w=torch.cat((e,(e+e[torch.randperm(DIM,generator=g)])*.5));data={};inv=[];spikes=0;ticks=0
    import h5py
    with h5py.File(path/"shd_train.h5","r") as tr,h5py.File(path/"shd_test.h5","r") as te:
        tr_s=set(map(int,tr["extra/speaker"][:]));te_s=set(map(int,te["extra/speaker"][:]))-tr_s
        for split,f,allowed,quota in (("train",tr,tr_s,4),("test",te,te_s,2)):
            ids=split_indices(f["labels"][:],f["extra/speaker"][:],allowed,quota,seed+100,ex[split]);rows=[]
            for i in ids:
                x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
                if cropped:raise RuntimeError("cropped input")
                ftr,_,s=simulate(seed,x,torch.ones(DIM),w,False);spikes+=s;ticks+=len(x);label=int(f["labels"][i])
                inv.append(dict(index=int(i),split=split,label=label,speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(x),native_feature_sha256=data_sha256(ftr),spikes=s));rows.append((int(i),label,ftr))
            data[split]=rows
    tr=data["train"];te=data["test"];labels=torch.tensor([r[1] for r in tr]);tl=torch.tensor([r[1] for r in te]);y=torch.nn.functional.one_hot(labels,20).float();ty=torch.nn.functional.one_hot(tl,20).float();x=torch.stack([r[2] for r in tr]);tx=torch.stack([r[2] for r in te]);old=labels<10;new=~old;rows=[];details={}
    for mode,sl in (("combined",slice(None)),("resource",slice(0,2*DIM)),("rate",slice(2*DIM,None))):
        xx=x[:,sl];tt=tx[:,sl];a=OneBitReplay(xx[old],32);z=a.restore(a.source_sha256,a.archive_sha256)
        details[mode]=dict(**a.report(),mse=float((z-xx[old]).square().mean()),source_sha256=a.source_sha256,archive_sha256=a.archive_sha256)
        variants={"old_before":(xx[old],y[old]),"new_only":(xx[new],y[new]),"exact_replay":(xx,y),"onebit_replay":(torch.cat((z,xx[new])),torch.cat((y[old],y[new])))}
        for arm,(a,b) in variants.items():
            rw=fit(a,b);p=scores(tt,rw)
            for (i,label,_),v in zip(te,p,strict=True):rows.append(dict(seed=seed,index=i,label=label,group="old" if label<10 else "new",arm=arm,encoding=mode,prediction=int(v.argmax()),correct=int(v.argmax())==label))
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_spikes=spikes,details=details,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3499,3511):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r);[ex[i["split"]].add(i["index"]) for i in r["inventory"]];print(seed,r["actual_native_ticks"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for arm in ("old_before","new_only","exact_replay","onebit_replay"):
        for mode in ("combined","resource","rate"):
            for group in ("old","new"):
                v=[r for r in rows if (r["arm"],r["encoding"],r["group"])==(arm,mode,group)];metrics[f"{arm}:{mode}:{group}"]=dict(n=len(v),correct=sum(r["correct"] for r in v))
    s=dict(metrics=metrics,details=[r["details"] for r in runs],actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
