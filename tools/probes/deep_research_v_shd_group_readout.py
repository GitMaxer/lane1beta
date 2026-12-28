#!/usr/bin/env python3
"""V197 training-speaker-selected resource/rate balance on actual native sensory features."""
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
from ziwago.research.group_scaled_readout import GroupReadout
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,ex,seed):
    g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);w=torch.cat((e,(e+e[torch.randperm(DIM,generator=g)])*.5));data={};inv=[];spikes=ticks=0
    import h5py
    with h5py.File(path/"shd_train.h5","r") as tr,h5py.File(path/"shd_test.h5","r") as te:
        tr_s=set(map(int,tr["extra/speaker"][:]));te_s=set(map(int,te["extra/speaker"][:]))-tr_s
        valid_s=set(sorted(tr_s)[-3:]);fit_s=tr_s-valid_s
        for split,role,f,allowed,quota in (("train","fit",tr,fit_s,3),("train","validation",tr,valid_s,1),("test","test",te,te_s,2)):
            excluded=set(ex[split]);rows=[]
            while True:
                ids=split_indices(f["labels"][:],f["extra/speaker"][:],allowed,quota,seed+100,excluded)
                bad=[i for i in ids if event_bins(f["spikes/times"][i],f["spikes/units"][i])[2]]
                if not bad:break
                for i in bad:
                    excluded.add(i);inv.append(dict(index=int(i),split=split,role="excluded_cropped",label=int(f["labels"][i]),speaker=int(f["extra/speaker"][i])))
            for i in ids:
                x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
                if cropped:raise RuntimeError("cropped input")
                ftr,_,s=simulate(seed,x,torch.ones(DIM),w,False);spikes+=s;ticks+=len(x);label=int(f["labels"][i])
                inv.append(dict(index=int(i),split=split,role=role,label=label,speaker=int(f["extra/speaker"][i]),events=total,input_sha256=data_sha256(x),native_feature_sha256=data_sha256(ftr),spikes=s));rows.append((int(i),label,ftr))
            data[role]=rows
    def collect(rr):
        x=torch.stack([r[2] for r in rr]);y=torch.nn.functional.one_hot(torch.tensor([r[1] for r in rr]),20).float();return x,y
    x,y=collect(data["fit"]);vx,vy=collect(data["validation"]);tx,ty=collect(data["test"]);grid=[];best=None
    for relative in (0.,.1,.3,1.,3.,10.):
        a=GroupReadout(x,y,2*DIM,relative,True);p=a.predict(vx);c=int((p.argmax(1)==vy.argmax(1)).sum());m=float((p-vy).square().mean())
        grid.append(dict(relative=relative,correct=c,mse=m));key=(c,-m,-relative)
        if best is None or key>best[0]:best=(key,relative)
    x,y=collect(data["fit"]+data["validation"]);arms={"raw_combined":scores(tx,fit(x,y)),"raw_resource":scores(tx[:,:2*DIM],fit(x[:,:2*DIM],y)),"raw_rate":scores(tx[:,2*DIM:],fit(x[:,2*DIM:],y)),"equal_group":GroupReadout(x,y,2*DIM,1.,True).predict(tx),"source_selected":GroupReadout(x,y,2*DIM,best[1],True).predict(tx)}
    rows=[]
    for arm,p in arms.items():
        for (i,label,_),v in zip(data["test"],p,strict=True):rows.append(dict(seed=seed,index=i,label=label,arm=arm,prediction=int(v.argmax()),correct=int(v.argmax())==label,mse=float((v-torch.nn.functional.one_hot(torch.tensor(label),20)).square().mean())))
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_spikes=spikes,grid=grid,selected_relative=best[1],fit_speakers=sorted(fit_s),validation_speakers=sorted(valid_s),test_speakers=sorted(te_s),rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3517,3527):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r);[ex[i["split"]].add(i["index"]) for i in r["inventory"]];print(seed,r["selected_relative"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for arm in ("raw_combined","raw_resource","raw_rate","equal_group","source_selected"):
        v=[r for r in rows if r["arm"]==arm];metrics[arm]=dict(n=len(v),correct=sum(r["correct"] for r in v),mean_mse=sum(r["mse"] for r in v)/len(v))
    s=dict(metrics=metrics,selected_relative=[r["selected_relative"] for r in runs],actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
