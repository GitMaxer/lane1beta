#!/usr/bin/env python3
"""V250 exact archived native acoustic rate+latency statistical revision."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import manifest,DIM,BINS,event_bins,split_indices
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.native_count_latency_archive import native_count_latency,decode_latency,NativeCountLatencyArchive
from ziwago.research.onebit_replay import OneBitReplay
from ziwago.research.sparse_latency_archive import SparseLatencyArchive
from ziwago.research.latent_stats_revision import LatentStatsRevision
from ziwago.research.two_timescale_spike_readout import temporal_features
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def extract(seed,x,w):
    syn=GenesisSynapse(DIM,64,USSynapseCfg(density=.1),seed=seed);syn.mask.copy_(w>0);syn._invalidate_mask_cache();syn.w_slow.copy_(2.*w);syn.w_fast.zero_();syn.externally_clocked=True;syn.learning_enabled=False;syn.glutamine_rate=16.
    pool=USNeuronPool(64,USNeuronCfg(stochastic=False));pool.reset_state(1);zero=torch.zeros(1,64);events=[]
    for v in x:
        out=pool.step(syn.drive(v[None]),zero,zero,capture_refractory_dwell=True);r=out.refractory_dwell_summary
        if not r["valid"] or r["emitted_supra_count"]!=int(out.s.sum()) or not bool(((out.s==0)|(out.s==1)).all()):raise RuntimeError("native comparator receipt")
        events.append(out.s[0].clone());syn.advance_time(1.,s_pre=v.clamp(0,.35),s_post=out.s,decay_weights=False,plasticity_enabled=False,spend_resource=True)
    s=torch.stack(events);n=len(s)//2;c0,l0=native_count_latency(s[:n]);c1,l1=native_count_latency(s[n:]);c=torch.cat((c0,c1));l=torch.cat((l0,l1))
    return c,l,int(s.sum()),data_sha256(s),{name:temporal_features(v,*tau) for tau in ((2.,12.),(4.,24.),(8.,48.)) for name,v in ((str(tau),s),("reverse:"+str(tau),torch.cat((s[:n].flip(0),s[n:].flip(0)))))}
@torch.no_grad()
def run(path,prior,seed,frozen=None):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);w=torch.cat((e,(e+e[torch.randperm(DIM,generator=g)])*.5));data={};inv=[];ticks=spikes=0
    import h5py
    with h5py.File(path/"shd_train.h5","r") as trf,h5py.File(path/"shd_test.h5","r") as tef:
        for split,f in (("train",trf),("test",tef)):
            rows=[]
            for r in prior["inventory"]:
                if r["split"]!=split or r.get("role")=="excluded_cropped":continue
                i=r["index"];x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i])
                if data_sha256(x)!=r["input_sha256"] or cropped:raise RuntimeError("matched recording drift")
                c,l,s,sha,temp=extract(seed,x,w);ticks+=len(x);spikes+=s
                if sha!=r["native_raster_sha256"]:raise RuntimeError("matched native raster drift")
                inv.append(r);rows.append((i,r["label"],c,l,temp))
            data[split]=rows
    tr=data["train"];te=data["test"];n=BINS//2;labels=torch.tensor([r[1] for r in tr]);tl=torch.tensor([r[1] for r in te]);y=torch.nn.functional.one_hot(labels,20).float();tc=torch.stack([r[2] for r in te]);tlcode=torch.stack([r[3] for r in te]);c=torch.stack([r[2] for r in tr]);l=torch.stack([r[3] for r in tr]);old=labels<10;new=~old
    fl=decode_latency(l,n);tf=decode_latency(tlcode,n)
    train_features={"rate":c,"rate_latency":torch.cat((c,fl),1)}
    test_features={"rate":tc,"rate_latency":torch.cat((tc,tf),1)}
    keys=[k for k in tr[0][4] if not k.startswith("reverse:")]
    for key in list(tr[0][4]):
        train_features[key]=torch.stack([r[4][key][0] for r in tr]);test_features[key]=torch.stack([r[4][key][0] for r in te])
    # Source stratified split: deterministic one train recording per class
    # held out for hyperparameter choice; evaluation Test split never used.
    val=torch.cat([(labels==i).nonzero().flatten()[:1] for i in labels.unique().tolist()]);train=torch.tensor([i for i in range(len(labels)) if i not in set(val.tolist())])
    source_grid={}
    for key in keys:
        for alpha in (0.,.25,.5,1.,2.):
            x=torch.cat((train_features["rate_latency"],alpha*train_features[key]),1)
            w=fit(x[train],y[train]);yp=scores(x[val],w).argmax(1);source_grid[f"{key}:{alpha}"]=int((yp==labels[val]).sum())
    if frozen is None:
        selected=max(source_grid,key=lambda k:(source_grid[k],-float(k.rsplit(":",1)[1]),-keys.index(k.rsplit(":",1)[0])))
    else:selected=frozen
    key,alpha=selected.rsplit(":",1);alpha=float(alpha);metrics={};rows=[]
    for arm,k,weight in (("rate_latency",key,0.),("aug_selected",key,alpha),("aug_fixed",keys[1],1.),("aug_reversed", "reverse:"+key,alpha)):
        x=torch.cat((train_features["rate_latency"],weight*train_features[k]),1);tx=torch.cat((test_features["rate_latency"],weight*test_features[k]),1)
        w=fit(x,y);p=scores(tx,w).argmax(1)
        metrics[arm]=dict(feature=k,alpha=weight,width=x.shape[1],old_correct=int(((p==tl)&(tl<y.shape[1]//2)).sum()),new_correct=int(((p==tl)&(tl>=y.shape[1]//2)).sum()),total_correct=int((p==tl).sum()),n=len(tl))
        for r,v in zip(te,p):rows.append(dict(seed=seed,index=r[0],label=r[1],arm=arm,prediction=int(v),correct=int(v)==r[1]))
    max_error=max(v[1] for r in (*tr,*te) for v in r[4].values())
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_spikes=spikes,metrics=metrics,selected=selected,source_grid=source_grid,max_error=max_error,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);prior=json.loads(a.matched_inventory.read_text());runs=[];rows=[]
    if prior["asset_hashes"]!=m:raise ValueError("matched manifest drift")
    frozen=None
    for p in prior["runs"]:
        seed=p["seed"];r=run(a.assets,p,seed,frozen);frozen=r["selected"];rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_native_ticks"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,matched_source=str(a.matched_inventory),repeat_source_intentional=True,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    s=dict(runs=[{k:v for k,v in r.items() if k not in ("inventory",)} for r in runs],actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
