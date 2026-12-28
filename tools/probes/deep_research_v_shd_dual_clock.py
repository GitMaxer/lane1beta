#!/usr/bin/env python3
"""V41 actual native SHD under non-circular silence insertion."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import (
    manifest,split_indices,event_bins,BINS,DIM,DualHippocampus,HippocampusCfg,
    export_runtime_tree,load_runtime_tree,data_sha256,predict_readout)
from tools.probes.deep_research_v_shd_temporal_robustness import previous_inventory,train_readout
from ziwago.research.dual_clock_bank import DualClockBank
KINDS=("base","onset_delay","interior_gap")
ARMS=("native_physical","event_only","dual_clock","bag")

def padded(stream,kind):
    if stream.shape!=(BINS,DIM):raise ValueError("invalid stream")
    silence=torch.zeros(12,DIM,dtype=stream.dtype)
    if kind=="base":return torch.cat((stream,silence,silence))
    if kind=="onset_delay":return torch.cat((silence,silence,stream))
    if kind=="interior_gap":return torch.cat((stream[:60],silence,stream[60:],silence))
    raise ValueError("unknown silence insertion")

@torch.no_grad()
def extract(owner,snapshot,digest,stream,alphas):
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=digest:raise RuntimeError("owner restore mismatch")
    event=DualClockBank(DIM,alphas,tuple(range(8)));dual=DualClockBank(DIM,alphas)
    for x in stream:
        clock=owner.tick_n;sub=owner.episodic.tick_n;old=owner.laplace.state.clone()
        out=owner.tick(x,ach=.5,adenosine=.1,learn=False,token_event=bool(x.norm()))
        if owner.tick_n!=clock+1 or owner.episodic.tick_n!=sub+1 or not torch.equal(out.laplace_state,alphas*old+x[None,None,:]):
            raise RuntimeError("native clock/recurrence mismatch")
        event.step(x);dual.step(x)
    return dict(native_physical=owner.laplace.state.clone().flatten(),event_only=event.state.flatten(),dual_clock=dual.state.flatten())

@torch.no_grad()
def run(path,prior,seed=1019,split_seed=20270101,train_per=8,test_per=4):
    import h5py
    m=manifest(path);excluded=previous_inventory(prior,m)
    owner=DualHippocampus(HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64),input_dim=DIM,seed=seed)
    owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot);alphas=owner.laplace.alphas.clone()
    rows=[];features={a:{t:[] for t in KINDS} for a in ARMS};native_ticks=0
    with h5py.File(path/"shd_train.h5","r") as train,h5py.File(path/"shd_test.h5","r") as test:
        tr_s=train["extra/speaker"][:];te_s=test["extra/speaker"][:];tr_l=train["labels"][:];te_l=test["labels"][:]
        train_speakers=set(map(int,tr_s));unseen=set(map(int,te_s))-train_speakers
        for split,file,indices,labs,speakers in (
            ("train",train,split_indices(tr_l,tr_s,train_speakers,train_per,split_seed,excluded["train"]),tr_l,tr_s),
            ("test",test,split_indices(te_l,te_s,unseen,test_per,split_seed+1,excluded["test"]),te_l,te_s)):
            for idx in indices:
                stream,total,cropped=event_bins(file["spikes/times"][idx],file["spikes/units"][idx])
                if cropped:raise RuntimeError("cropped event stream")
                bag=stream.sum(0).repeat(8,1).flatten();hashes={}
                for kind in KINDS:
                    x=padded(stream,kind)
                    if not torch.equal(x[x.count_nonzero(dim=1)>0],stream[stream.count_nonzero(dim=1)>0]):
                        raise RuntimeError("nonzero order/mass mismatch")
                    f=extract(owner,snapshot,base,x,alphas);f["bag"]=bag
                    for a in ARMS:features[a][kind].append(f[a])
                    hashes[kind]={a:data_sha256(f[a]) for a in ARMS};native_ticks+=len(x)
                for kind in KINDS[1:]:
                    if hashes[kind]["event_only"]!=hashes["base"]["event_only"] or hashes[kind]["bag"]!=hashes["base"]["bag"]:
                        raise RuntimeError("event-clock exact invariance failed")
                rows.append(dict(index=idx,split=split,label=int(labs[idx]),speaker=int(speakers[idx]),events=total,state_hashes=hashes))
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("final owner rollback mismatch")
    tr=[i for i,r in enumerate(rows) if r["split"]=="train"];te=[i for i,r in enumerate(rows) if r["split"]=="test"]
    if {rows[i]["speaker"] for i in tr}&{rows[i]["speaker"] for i in te}:raise RuntimeError("speaker leakage")
    y=torch.nn.functional.one_hot(torch.tensor([r["label"] for r in rows]),20).float()
    results=[];calibration={}
    for arm in ARMS:
        f={kind:torch.stack(features[arm][kind]) for kind in KINDS}
        for aug in (False,True):
            fit,cal=train_readout(f["base"][tr],f["onset_delay"][tr],y[tr],[rows[i]["speaker"] for i in tr],aug)
            calibration[f"{arm}:{aug}"]=cal
            for kind in KINDS:
                pred=predict_readout(fit,f[kind][te]).argmax(1)
                for i,k in zip(te,pred.tolist(),strict=True):
                    results.append(dict(index=rows[i]["index"],label=rows[i]["label"],speaker=rows[i]["speaker"],arm=arm,augmented=aug,transform=kind,prediction=k,correct=k==rows[i]["label"]))
    return dict(asset_hashes=m,seed=seed,split_seed=split_seed,train_rows=len(tr),test_rows=len(te),unique_input_events=sum(r["events"] for r in rows),total_input_event_presentations=3*sum(r["events"] for r in rows),native_local_ticks=native_ticks,feature_slots=8*DIM,inventory=rows,calibration=calibration,results=results,release_permitted=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--prior",type=Path,action="append",required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);r=run(a.assets,a.prior);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    summary={k:r[k] for k in ("train_rows","test_rows","unique_input_events","total_input_event_presentations","native_local_ticks","feature_slots")}
    summary["metrics"]={f"{arm}:{aug}:{kind}":sum(x["correct"] for x in r["results"] if x["arm"]==arm and x["augmented"]==aug and x["transform"]==kind) for arm in ARMS for aug in (False,True) for kind in KINDS}
    (d/"summary.json").write_text(json.dumps(summary,indent=2)+"\n");print(summary)
if __name__=="__main__":main()
