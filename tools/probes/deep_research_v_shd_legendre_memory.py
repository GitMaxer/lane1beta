#!/usr/bin/env python3
"""V74 fresh speaker-disjoint public SHD linear delay-memory controls."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,split_indices,event_bins,BINS,DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256,predict_readout,TemporalOrderBank
from tools.probes.deep_research_v_shd_temporal_robustness import previous_inventory,train_readout
from tools.probes.deep_research_v_shd_dual_clock import padded,KINDS
from ziwago.research.legendre_memory import LegendreMemory
from ziwago.research.dual_clock_bank import DualClockBank
ARMS=("native_physical","antisymmetric","event_only","legendre144","legendre72","histogram")

@torch.no_grad()
def extract(owner,snapshot,digest,stream,alphas):
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=digest:raise RuntimeError("native restore mismatch")
    anti=TemporalOrderBank(DIM,alphas);event=DualClockBank(DIM,alphas,tuple(range(8)))
    l1=LegendreMemory(DIM,144.);l2=LegendreMemory(DIM,72.);hist=torch.zeros(8,DIM)
    for k,x in enumerate(stream):
        tick=owner.tick_n;sub=owner.episodic.tick_n;old=owner.laplace.state.clone()
        out=owner.tick(x,ach=.5,adenosine=.1,learn=False,token_event=bool(x.norm()))
        if owner.tick_n!=tick+1 or owner.episodic.tick_n!=sub+1 or not torch.equal(out.laplace_state,alphas*old+x[None,None,:]):raise RuntimeError("native recurrence mismatch")
        anti.step(x[None]);event.step(x);l1.step(x);l2.step(x);hist[min(7,k*8//len(stream))]+=x
    return dict(native_physical=owner.laplace.state.clone().flatten(),antisymmetric=anti.state.flatten(),event_only=event.state.flatten(),legendre144=l1.state.flatten(),legendre72=l2.state.flatten(),histogram=hist.flatten())

@torch.no_grad()
def run(path,prior,seed=1637,split_seed=20270121,train_per=8,test_per=4):
    import h5py
    m=manifest(path);excluded=previous_inventory(prior,m)
    owner=DualHippocampus(HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64),input_dim=DIM,seed=seed)
    owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot);alphas=owner.laplace.alphas.clone()
    rows=[];inventory=[];features={a:{t:[] for t in KINDS} for a in ARMS};ticks=0;events=0
    with h5py.File(path/"shd_train.h5","r") as train,h5py.File(path/"shd_test.h5","r") as test:
        tr_s=train["extra/speaker"][:];te_s=test["extra/speaker"][:];tr_l=train["labels"][:];te_l=test["labels"][:]
        train_speakers=set(map(int,tr_s));unseen=set(map(int,te_s))-train_speakers
        for split,file,indices,labs,speakers,quota in (
            ("train",train,split_indices(tr_l,tr_s,train_speakers,train_per+2,split_seed,excluded["train"]),tr_l,tr_s,train_per),
            ("test",test,split_indices(te_l,te_s,unseen,test_per+2,split_seed+1,excluded["test"]),te_l,te_s,test_per)):
            selected={i:0 for i in range(20)}
            for idx in indices:
                label=int(labs[idx])
                if selected[label]>=quota:continue
                stream,total,cropped=event_bins(file["spikes/times"][idx],file["spikes/units"][idx])
                receipt=dict(index=idx,split=split,label=label,speaker=int(speakers[idx]),events=total,cropped=cropped)
                if cropped:inventory.append(receipt|dict(role="duration_exclusion"));continue
                selected[label]+=1;inventory.append(receipt|dict(role="observed"));rows.append(receipt)
                for kind in KINDS:
                    x=padded(stream,kind)
                    if not torch.equal(x[x.count_nonzero(dim=1)>0],stream[stream.count_nonzero(dim=1)>0]):raise RuntimeError("event order/mass mismatch")
                    f=extract(owner,snapshot,base,x,alphas)
                    for a in ARMS:features[a][kind].append(f[a])
                    ticks+=len(x);events+=total
            if any(n!=quota for n in selected.values()):raise RuntimeError("insufficient duration-eligible balance")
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
    return dict(asset_hashes=m,seed=seed,split_seed=split_seed,train_rows=len(tr),test_rows=len(te),unique_input_events=sum(r["events"] for r in rows),total_input_event_presentations=events,native_local_ticks=ticks,inventory=inventory,calibration=calibration,results=results,delay_parameters={str(w):LegendreMemory(DIM,w).report() for w in (72.,144.)},release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--prior",type=Path,action="append",required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);r=run(a.assets,a.prior);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    summary={k:r[k] for k in ("train_rows","test_rows","unique_input_events","total_input_event_presentations","native_local_ticks","delay_parameters")}
    summary["metrics"]={f"{arm}:{aug}:{kind}":sum(x["correct"] for x in r["results"] if x["arm"]==arm and x["augmented"]==aug and x["transform"]==kind) for arm in ARMS for aug in (False,True) for kind in KINDS}
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print(summary)
if __name__=="__main__":main()
