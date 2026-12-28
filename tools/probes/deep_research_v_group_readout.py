#!/usr/bin/env python3
"""V198 visual training-recording-selected resource/rate balance."""
from __future__ import annotations
import argparse,json,sys,hashlib,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import DIM,event_bins
from tools.probes.deep_research_v_shd_local_resource_soma import simulate
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
from ziwago.research.group_scaled_readout import GroupReadout
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);w=torch.cat((e,(e+e[torch.randperm(DIM,generator=g)])*.5));data={};inv=[];spikes=ticks=0
    data={"fit":[],"validation":[],"test":[]}
    for split,quota in (("Train",8),("Test",4)):
        with zipfile.ZipFile(path/(split+".zip")) as f:
            names=[n for n in f.namelist() if n.endswith(".bin") and n not in ex]
            for label in range(10):
                selected=0
                for n in rng.permutation(sorted(v for v in names if int(v.split("/")[1])==label)):
                    n=str(n);raw=f.read(n);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
                    if h in hashes or rc["cropped"]:continue
                    hashes.add(h);role=("fit" if selected<6 else "validation") if split=="Train" else "test"
                    ftr,_,s=simulate(seed,x,torch.ones(DIM),w,False);spikes+=s;ticks+=len(x)
                    inv.append(dict(index=n,split=split,role=role,label=label,sha256=h,events=rc["events"],native_feature_sha256=data_sha256(ftr),spikes=s));data[role].append((n,label,ftr));selected+=1
                    if selected==quota:break
                if selected!=quota:raise RuntimeError("not enough actual fresh recordings")
    def collect(rr):
        x=torch.stack([r[2] for r in rr]);y=torch.nn.functional.one_hot(torch.tensor([r[1] for r in rr]),10).float();return x,y
    x,y=collect(data["fit"]);vx,vy=collect(data["validation"]);tx,ty=collect(data["test"]);grid=[];best=None
    for relative in (0.,.1,.3,1.,3.,10.):
        a=GroupReadout(x,y,2*DIM,relative,True);p=a.predict(vx);c=int((p.argmax(1)==vy.argmax(1)).sum());m=float((p-vy).square().mean())
        grid.append(dict(relative=relative,correct=c,mse=m));key=(c,-m,-relative)
        if best is None or key>best[0]:best=(key,relative)
    x,y=collect(data["fit"]+data["validation"]);arms={"raw_combined":scores(tx,fit(x,y)),"raw_resource":scores(tx[:,:2*DIM],fit(x[:,:2*DIM],y)),"raw_rate":scores(tx[:,2*DIM:],fit(x[:,2*DIM:],y)),"equal_group":GroupReadout(x,y,2*DIM,1.,True).predict(tx),"source_selected":GroupReadout(x,y,2*DIM,best[1],True).predict(tx)}
    rows=[]
    for arm,p in arms.items():
        for (i,label,_),v in zip(data["test"],p,strict=True):rows.append(dict(seed=seed,index=i,label=label,arm=arm,prediction=int(v.argmax()),correct=int(v.argmax())==label,mse=float((v-torch.nn.functional.one_hot(torch.tensor(label),10)).square().mean())))
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_spikes=spikes,grid=grid,selected_relative=best[1],rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3533,3539):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["selected_relative"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for arm in ("raw_combined","raw_resource","raw_rate","equal_group","source_selected"):
        v=[r for r in rows if r["arm"]==arm];metrics[arm]=dict(n=len(v),correct=sum(r["correct"] for r in v),mean_mse=sum(r["mse"] for r in v)/len(v))
    s=dict(metrics=metrics,selected_relative=[r["selected_relative"] for r in runs],actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
