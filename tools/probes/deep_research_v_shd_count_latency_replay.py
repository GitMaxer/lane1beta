#!/usr/bin/env python3
"""V222 frozen actual native count+first-spike latent replay acoustic reserve."""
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
    return c,l,int(s.sum()),data_sha256(s)
@torch.no_grad()
def run(path,ex,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);w=torch.cat((e,(e+e[torch.randperm(DIM,generator=g)])*.5));data={};inv=[];ticks=spikes=0
    import h5py
    with h5py.File(path/"shd_train.h5","r") as trf,h5py.File(path/"shd_test.h5","r") as tef:
        tr_s=set(map(int,trf["extra/speaker"][:]));te_s=set(map(int,tef["extra/speaker"][:]))-tr_s
        for split,f,allowed,quota in (("train",trf,tr_s,4),("test",tef,te_s,2)):
            excluded=set(ex[split]);rows=[]
            while True:
                ids=split_indices(f["labels"][:],f["extra/speaker"][:],allowed,quota,seed+100,excluded)
                bad=[i for i in ids if event_bins(f["spikes/times"][i],f["spikes/units"][i])[2]]
                if not bad:break
                for i in bad:excluded.add(i);inv.append(dict(index=int(i),split=split,role="excluded_cropped",label=int(f["labels"][i]),speaker=int(f["extra/speaker"][i])))
            for i in ids:
                x,total,cropped=event_bins(f["spikes/times"][i],f["spikes/units"][i]);label=int(f["labels"][i]);c,l,s,sha=extract(seed,x,w);ticks+=len(x);spikes+=s
                inv.append(dict(index=int(i),split=split,label=label,speaker=int(f["extra/speaker"][i]),input_sha256=data_sha256(x),events=total,native_raster_sha256=sha,spikes=s));rows.append((int(i),label,c,l))
            data[split]=rows
    tr=data["train"];te=data["test"];n=BINS//2;labels=torch.tensor([r[1] for r in tr]);tl=torch.tensor([r[1] for r in te]);y=torch.nn.functional.one_hot(labels,20).float();tc=torch.stack([r[2] for r in te]);tlcode=torch.stack([r[3] for r in te]);c=torch.stack([r[2] for r in tr]);l=torch.stack([r[3] for r in tr]);old=labels<10;new=~old
    archive=NativeCountLatencyArchive(c[old],l[old],n);dc,dl=archive.restore();fl=decode_latency(l,n);tf=decode_latency(tlcode,n)
    if not torch.equal(dc,c[old]) or not torch.equal(dl,fl[old]):raise RuntimeError("exact count-latency replay mismatch")
    rows=[];details={}
    for mode,x,tx,z in (("rate",c,tc,dc),("latency",fl,tf,dl),("hybrid",torch.cat((c,fl),1),torch.cat((tc,tf),1),torch.cat((dc,dl),1))):
        q=OneBitReplay(x[old]);lossy=q.restore(q.source_sha256,q.archive_sha256);details[mode]=q.report()
        variants={"exact":(x,y),"count_latency":(torch.cat((z,x[new])),torch.cat((y[old],y[new]))),"onebit":(torch.cat((lossy,x[new])),torch.cat((y[old],y[new])))}
        for arm,(a,b) in variants.items():
            read=fit(a,b);p=scores(tx,read)
            for (i,label,_,_),v in zip(te,p,strict=True):rows.append(dict(seed=seed,index=i,label=label,group="old" if label<10 else "new",encoding=mode,arm=arm,prediction=int(v.argmax()),correct=int(v.argmax())==label))
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_spikes=spikes,archive=archive.report(),onebit=details,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3709,3719):
        r=run(a.assets,ex,seed);rows.extend(r.pop("rows"));runs.append(r);[ex[i["split"]].add(i["index"]) for i in r["inventory"]];print(seed,r["actual_native_ticks"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for mode in ("rate","latency","hybrid"):
        for arm in ("exact","count_latency","onebit"):
            for group in ("old","new"):
                v=[r for r in rows if (r["encoding"],r["arm"],r["group"])==(mode,arm,group)];metrics[f"{mode}:{arm}:{group}"]=dict(n=len(v),correct=sum(r["correct"] for r in v))
    s=dict(metrics=metrics,archives=[r["archive"] for r in runs],onebit=[r["onebit"] for r in runs],actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
