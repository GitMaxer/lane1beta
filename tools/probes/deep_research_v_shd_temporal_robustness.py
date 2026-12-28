#!/usr/bin/env python3
"""V40 public SHD reserve: native chronology, cyclic shift and reversal.

Same event mass, same feature dimension, same native tick count. Train
only on clean chronology or predeclared cyclic-shift augmentation.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import (
    manifest,split_indices,event_bins,BINS,DIM,ARMS,DualHippocampus,HippocampusCfg,
    export_runtime_tree,load_runtime_tree,data_sha256,TemporalOrderBank,fit_readout,predict_readout)
TRANSFORMS=("clean","shift","reverse")
SHIFT=12

def permute(stream,kind):
    if stream.shape!=(BINS,DIM):raise ValueError("invalid input bin shape")
    if kind=="clean":return stream.clone()
    if kind=="shift":return stream.roll(SHIFT,0)
    if kind=="reverse":return stream.flip((0,))
    raise ValueError("unknown transformation")

def previous_inventory(paths,assets):
    excluded={s:set() for s in ("train","test")}
    for p in paths:
        raw=json.loads(p.read_text())
        if raw["asset_hashes"]!=assets:raise ValueError("dataset hash mismatch")
        for r in raw["inventory"]:
            if r["index"] in excluded[r["split"]]:raise ValueError("overlapping previous inventory")
            excluded[r["split"]].add(r["index"])
    return excluded

@torch.no_grad()
def extract_stream(owner,snapshot,digest,stream,alphas):
    if load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True) is not owner or data_sha256(export_runtime_tree(owner))!=digest:
        raise RuntimeError("owner restore mismatch")
    anti=TemporalOrderBank(DIM,alphas);hist=torch.zeros(8,DIM)
    for k,x in enumerate(stream):
        tick=owner.tick_n;sub=owner.episodic.tick_n;old=owner.laplace.state.clone()
        out=owner.tick(x,ach=.5,adenosine=.1,learn=False,token_event=bool(x.norm()))
        if owner.tick_n!=tick+1 or owner.episodic.tick_n!=sub+1 or not torch.equal(out.laplace_state,alphas*old+x[None,None,:]):
            raise RuntimeError("native clock/recurrence mismatch")
        anti.step(x[None]);hist[min(7,k*8//BINS)]+=x
    # Canonical sum in original order computed by caller to avoid FP
    # reassociation changing the order-free control.
    return {"native_laplace":owner.laplace.state.clone().flatten(),
            "antisymmetric":anti.state.clone().flatten(),"time_histogram":hist.flatten()}

def train_readout(clean,shift,y,sp,augmented):
    # Train-speaker CV, augmentation never crosses groups.
    groups=sorted(set(sp));fold={s:k%3 for k,s in enumerate(groups)}
    candidates=[]
    for ridge in (.01,.1,1.,10.,100.):
        for norm in (False,True):
            correct=n=0
            for f in range(3):
                a=[i for i,s in enumerate(sp) if fold[s]!=f];b=[i for i,s in enumerate(sp) if fold[s]==f]
                xx=clean[a];yy=y[a]
                if augmented:xx=torch.cat((xx,shift[a]));yy=torch.cat((yy,yy))
                fit=fit_readout(xx,yy,ridge=ridge,normalize=norm)
                for x in (clean[b],shift[b]) if augmented else (clean[b],):
                    pred=predict_readout(fit,x).argmax(1)
                    correct+=int((pred==y[b].argmax(1)).sum());n+=len(b)
            candidates.append(dict(ridge=ridge,normalize=norm,correct=correct,n=n))
    best=max(candidates,key=lambda v:(v["correct"],v["ridge"],not v["normalize"]))
    xx=torch.cat((clean,shift)) if augmented else clean;yy=torch.cat((y,y)) if augmented else y
    return fit_readout(xx,yy,ridge=best["ridge"],normalize=best["normalize"]),dict(selected=best,grid=candidates)

@torch.no_grad()
def run(path,prior,seed=1013,split_seed=20261231,train_per=10,test_per=5):
    import h5py
    m=manifest(path);excluded=previous_inventory(prior,m)
    owner=DualHippocampus(HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64),input_dim=DIM,seed=seed)
    owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot);alphas=owner.laplace.alphas.clone()
    rows=[];features={a:{t:[] for t in TRANSFORMS} for a in ARMS};native_ticks=0
    with h5py.File(path/"shd_train.h5","r") as train,h5py.File(path/"shd_test.h5","r") as test:
        tr_s=train["extra/speaker"][:];te_s=test["extra/speaker"][:];tr_l=train["labels"][:];te_l=test["labels"][:]
        train_speakers=set(map(int,tr_s));unseen=set(map(int,te_s))-train_speakers
        for split,file,indices,labs,speakers in (
            ("train",train,split_indices(tr_l,tr_s,train_speakers,train_per,split_seed,excluded["train"]),tr_l,tr_s),
            ("test",test,split_indices(te_l,te_s,unseen,test_per,split_seed+1,excluded["test"]),te_l,te_s)):
            for idx in indices:
                stream,total,cropped=event_bins(file["spikes/times"][idx],file["spikes/units"][idx])
                if cropped:raise RuntimeError("cropped event stream")
                bag=stream.sum(0).repeat(8,1).flatten()
                hashes={}
                for kind in TRANSFORMS:
                    x=permute(stream,kind)
                    # Compare exact multiset of each channel, not an
                    # approximate sum. Time bins are only permuted.
                    if not torch.equal(x.sort(dim=0).values,stream.sort(dim=0).values):
                        raise RuntimeError("bin/event mass mismatch")
                    f=extract_stream(owner,snapshot,base,x,alphas);f["bag"]=bag
                    for a in ARMS:features[a][kind].append(f[a])
                    hashes[kind]=data_sha256(x);native_ticks+=BINS
                rows.append(dict(index=idx,split=split,label=int(labs[idx]),speaker=int(speakers[idx]),events=total,input_hashes=hashes))
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("final owner rollback mismatch")
    tr=[i for i,r in enumerate(rows) if r["split"]=="train"];te=[i for i,r in enumerate(rows) if r["split"]=="test"]
    if {rows[i]["speaker"] for i in tr}&{rows[i]["speaker"] for i in te}:raise RuntimeError("speaker leakage")
    y=torch.nn.functional.one_hot(torch.tensor([r["label"] for r in rows]),20).float()
    results=[];calibration={}
    for arm in ARMS:
        f={kind:torch.stack(features[arm][kind]) for kind in TRANSFORMS}
        for aug in (False,True):
            fit,cal=train_readout(f["clean"][tr],f["shift"][tr],y[tr],[rows[i]["speaker"] for i in tr],aug)
            calibration[f"{arm}:{aug}"]=cal
            for kind in TRANSFORMS:
                pred=predict_readout(fit,f[kind][te]).argmax(1)
                for i,k in zip(te,pred.tolist(),strict=True):
                    results.append(dict(index=rows[i]["index"],label=rows[i]["label"],speaker=rows[i]["speaker"],arm=arm,augmented=aug,transform=kind,prediction=k,correct=k==rows[i]["label"],state_sha256=data_sha256(f[kind][i])))
    return dict(asset_hashes=m,seed=seed,split_seed=split_seed,train_rows=len(tr),test_rows=len(te),unique_input_events=sum(r["events"] for r in rows),total_input_event_presentations=3*sum(r["events"] for r in rows),native_local_ticks=native_ticks,feature_slots=8*DIM,inventory=rows,calibration=calibration,results=results,release_permitted=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--prior",type=Path,action="append",required=True);p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--train-per-class",type=int,default=10);p.add_argument("--test-per-class",type=int,default=5)
    a=p.parse_args();torch.set_num_threads(1)
    r=run(a.assets,a.prior,train_per=a.train_per_class,test_per=a.test_per_class);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    summary={k:r[k] for k in ("train_rows","test_rows","unique_input_events","total_input_event_presentations","native_local_ticks","feature_slots")}
    summary["metrics"]={f"{arm}:{aug}:{kind}":sum(x["correct"] for x in r["results"] if x["arm"]==arm and x["augmented"]==aug and x["transform"]==kind) for arm in ARMS for aug in (False,True) for kind in TRANSFORMS}
    (d/"summary.json").write_text(json.dumps(summary,indent=2)+"\n");print(summary)
if __name__=="__main__":main()
