#!/usr/bin/env python3
"""V77 actual public events, detached idle-power numerical and cost audit."""
from __future__ import annotations
import argparse,json,sys,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.research.idle_legendre import IdleLegendre
from ziwago.research.legendre_memory import LegendreMemory
from ziwago.research.nmnist_events import event_bins as vision_bins
from tools.probes.deep_research_v_nmnist_transfer import manifest as vision_manifest
from tools.probes.deep_research_v_shd_native_memory import manifest as shd_manifest,event_bins as shd_bins,DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256

def probe(stream,owner,snapshot,digest,window):
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=digest:raise RuntimeError("native owner rollback mismatch")
    dense=LegendreMemory(DIM,window);idle=IdleLegendre(DIM,window,max_idle=4095);reference=torch.zeros_like(idle.state)
    idle_n=0;worst32=worst64=0.;events=0
    for x in stream:
        clock=owner.tick_n;sub=owner.episodic.tick_n;owner.tick(x,ach=.5,adenosine=.1,learn=False,token_event=bool(x.count_nonzero()))
        if owner.tick_n!=clock+1 or owner.episodic.tick_n!=sub+1:raise RuntimeError("physical clock lost")
        dense.step(x);reference=idle.a@reference+idle.b*x.double()[None,:]
        if not bool(x.count_nonzero()):idle_n+=1;continue
        idle.idle(idle_n);idle_n=0;idle.step(x);events+=1
        worst32=max(worst32,float((idle.state-dense.state.double()).abs().max()))
        worst64=max(worst64,float((idle.state-reference).abs().max()))
    idle.idle(idle_n)
    worst32=max(worst32,float((idle.state-dense.state.double()).abs().max()));worst64=max(worst64,float((idle.state-reference).abs().max()))
    if worst64>1e-10:raise RuntimeError("detached power recurrence numerical error")
    return dict(idle.report(),native_physical_ticks=len(stream),nonzero_bins=events,max_abs_fp32=worst32,max_abs_fp64=worst64)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--shd",type=Path,required=True);p.add_argument("--nmnist",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);import h5py
    m=dict(shd=shd_manifest(a.shd),nmnist=vision_manifest(a.nmnist));rng=np.random.default_rng(1673);rows=[]
    owner=DualHippocampus(HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64),input_dim=DIM,seed=1673);owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot)
    def cases(source,idx,stream,events):
        for kind,x in ("base",stream),("long_gap",torch.cat((stream[:len(stream)//2],torch.zeros(256,DIM),stream[len(stream)//2:],torch.zeros(256,DIM)))):
            for window in (72.,144.):
                r=probe(x,owner,snapshot,base,window);rows.append(dict(source=source,index=idx,kind=kind,window=window,actual_input_events=events,**r))
    with h5py.File(a.shd/"shd_train.h5","r") as f:
        selected=0
        for idx in rng.permutation(len(f["labels"])):
            if selected==20:break
            x,n,c=shd_bins(f["spikes/times"][idx],f["spikes/units"][idx])
            if not c:cases("shd_train",int(idx),x,n);selected+=1
        if selected!=20:raise RuntimeError("missing public SHD events")
    with zipfile.ZipFile(a.nmnist/"Train.zip") as z:
        names=sorted(n for n in z.namelist() if n.endswith(".bin"));selected=0
        for name in rng.permutation(names):
            if selected==20:break
            x,r=vision_bins(z.read(name))
            if not r["cropped"]:cases("nmnist_train",str(name),x,r["events"]);selected+=1
        if selected!=20:raise RuntimeError("missing public vision events")
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("final owner rollback mismatch")
    summary={}
    for s in ("shd_train","nmnist_train"):
        for k in ("base","long_gap"):
            v=[r for r in rows if r["source"]==s and r["kind"]==k]
            summary[f"{s}:{k}"]=dict(native_ticks=sum(r["native_physical_ticks"] for r in v),logical_ticks=sum(r["logical_ticks"] for r in v),state_transitions=sum(r["executed_state_transitions"] for r in v),max_abs_fp32=max(r["max_abs_fp32"] for r in v),max_abs_fp64=max(r["max_abs_fp64"] for r in v))
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(dict(asset_hashes=m,rows=rows,release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print(summary)
if __name__=="__main__":main()
