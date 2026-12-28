#!/usr/bin/env python3
"""V201 frozen exact native count replay on fresh visual class-incremental reserve."""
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
from ziwago.research.onebit_replay import OneBitReplay
from ziwago.research.exact_count_replay import ExactCountReplay
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);w=torch.cat((e,(e+e[torch.randperm(DIM,generator=g)])*.5));data={};inv=[];spikes=0;ticks=0
    for split,quota in (("Train",6),("Test",4)):
        rows=[]
        with zipfile.ZipFile(path/(split+".zip")) as f:
            names=[n for n in f.namelist() if n.endswith(".bin") and n not in ex]
            for label in range(10):
                selected=0
                for n in rng.permutation(sorted(v for v in names if int(v.split("/")[1])==label)):
                    n=str(n);raw=f.read(n);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
                    if h in hashes or rc["cropped"]:continue
                    hashes.add(h);ftr,_,s=simulate(seed,x,torch.ones(DIM),w,False);spikes+=s;ticks+=len(x)
                    inv.append(dict(index=n,split=split,label=label,sha256=h,events=rc["events"],native_feature_sha256=data_sha256(ftr),spikes=s));rows.append((n,label,ftr));selected+=1
                    if selected==quota:break
                if selected!=quota:raise RuntimeError("not enough actual fresh recordings")
        data[split.lower()]=rows
    tr=data["train"];te=data["test"];labels=torch.tensor([r[1] for r in tr]);tl=torch.tensor([r[1] for r in te]);y=torch.nn.functional.one_hot(labels,10).float();ty=torch.nn.functional.one_hot(tl,10).float();x=torch.stack([r[2] for r in tr]);tx=torch.stack([r[2] for r in te]);old=labels<5;new=~old;rows=[];details={}
    for mode,sl in (("combined",slice(None)),("rate",slice(2*DIM,None))):
        xx=x[:,sl];tt=tx[:,sl];a=OneBitReplay(xx[old],32);z=a.restore(a.source_sha256,a.archive_sha256)
        rate=x[old,2*DIM:];c=ExactCountReplay(rate,36);decoded=c.restore(c.source_sha256,c.archive_sha256)
        if mode=="combined":
            exact=torch.cat((x[old,:2*DIM],decoded),dim=1);mixed=torch.cat((x[old,:2*DIM].half().float(),decoded),dim=1)
            raw_resource_bytes=x[old,:2*DIM].numel()*4;half_resource_bytes=raw_resource_bytes//2
        else:exact=mixed=decoded;raw_resource_bytes=half_resource_bytes=0
        if not torch.equal(exact,xx[old]):raise RuntimeError("exact count native replay mismatch")
        details[mode]=dict(onebit=a.report(),count=c.report(),raw_resource_bytes=raw_resource_bytes,half_resource_bytes=half_resource_bytes,exact_total_payload=raw_resource_bytes+c.report()["packed_payload_bytes"],mixed_total_payload=half_resource_bytes+c.report()["packed_payload_bytes"])
        variants={"exact_replay":(xx,y),"onebit_replay":(torch.cat((z,xx[new])),torch.cat((y[old],y[new]))),"count_exact":(torch.cat((exact,xx[new])),torch.cat((y[old],y[new]))),"count_half_resource":(torch.cat((mixed,xx[new])),torch.cat((y[old],y[new])))}
        for arm,(a,b) in variants.items():
            rw=fit(a,b);p=scores(tt,rw)
            for (i,label,_),v in zip(te,p,strict=True):rows.append(dict(seed=seed,index=i,label=label,group="old" if label<5 else "new",arm=arm,encoding=mode,prediction=int(v.argmax()),correct=int(v.argmax())==label))
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_spikes=spikes,details=details,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3577,3581):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["actual_native_ticks"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for arm in ("exact_replay","onebit_replay","count_exact","count_half_resource"):
        for mode in ("combined","rate"):
            for group in ("old","new"):
                v=[r for r in rows if (r["arm"],r["encoding"],r["group"])==(arm,mode,group)];metrics[f"{arm}:{mode}:{group}"]=dict(n=len(v),correct=sum(r["correct"] for r in v))
    s=dict(metrics=metrics,details=[r["details"] for r in runs],actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
