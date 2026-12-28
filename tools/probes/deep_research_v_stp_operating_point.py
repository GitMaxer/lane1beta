#!/usr/bin/env python3
"""V169 train-only operating point calibration for native resource-limited TTFS."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from tools.probes.deep_research_v_shd_temporal_robustness import train_readout,predict_readout
from ziwago.research.nmnist_events import event_bins,DIM
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.native_ttfs import encode_spikes
from ziwago.organism.trainer_handoff import data_sha256
STP=("no_spend","gln1","gln16")
SCALES=(.8,1.2,1.6,2.);MODES=("rate","first_native","hybrid","resource","rate_resource","rate_duplicate")
VIEWS=("base","delay","dropout")
@torch.no_grad()
def extract(x,w,arm,seed,scale):
    pool=USNeuronPool(64,USNeuronCfg(stochastic=False));pool.reset_state(1);zero=torch.zeros(1,64);rows=[];spikes=0
    syn=GenesisSynapse(DIM,64,USSynapseCfg(density=.1),seed=seed);syn.mask.copy_(w>0);syn._invalidate_mask_cache();syn.w_slow.copy_(scale*w);syn.w_fast.zero_();syn.externally_clocked=True;syn.learning_enabled=False
    syn.glutamine_rate=float(arm.removeprefix("gln")) if arm!="no_spend" else 1.;before=data_sha256(syn.w_slow)
    onset=int(x.norm(dim=1).gt(0).to(torch.int64).argmax()) if x.norm()>0 else 0
    for v in x:
        ampa=syn.drive(v[None]);out=pool.step(ampa,zero,zero,capture_refractory_dwell=True)
        s=out.refractory_dwell_summary
        if not s["valid"] or s["emitted_supra_count"]!=int(out.s.sum()):raise RuntimeError("native comparator receipt mismatch")
        rows.append(out.s[0].clone());spikes+=int(out.s.sum())
        syn.advance_time(1.,s_pre=v,s_post=out.s,decay_weights=False,plasticity_enabled=False,spend_resource=arm!="no_spend")
    if data_sha256(syn.w_slow)!=before:raise RuntimeError("fixed native projection changed")
    m=syn.mask;active=m.any(0);ix=m.to(torch.int64).argmax(0);u=syn.u_syn[ix,torch.arange(DIM)]
    if bool(((syn.u_syn!=u[None,:])&m).any()):raise RuntimeError("unexpected heterogeneous resource")
    resource=torch.where(active,1.-u,torch.zeros_like(u)).repeat(2);ss=torch.stack(rows);rate=encode_spikes(ss,onset,"rate")
    feat={m:encode_spikes(ss,onset,m) for m in ("rate","first_native","hybrid","rate_duplicate")}
    feat.update(resource=resource,rate_resource=torch.cat((rate,resource)))
    return feat,dict(physical_ticks=len(x),spikes=spikes,active_cells=int(ss.any(0).sum()),pre_onset_spikes=int(ss[:onset].sum()),onset=onset,spike_sha256=data_sha256(ss),mean_resource=float(u[active].mean()),native_resource_sha256=data_sha256(syn.u_syn))
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);perm=torch.randperm(DIM,generator=g)
    eye=torch.eye(DIM);w=torch.cat((eye,(eye+eye[perm])*.5));inventory=[];data={a:{m:{v:[] for v in VIEWS} for m in MODES} for a in STP};ticks=spikes=0;rows=[]
    streams=[]
    for split,quota in (("Train",6),("Test",3)):
        with zipfile.ZipFile(path/(split+".zip")) as f:
            names=[n for n in f.namelist() if n.endswith(".bin") and n not in ex]
            for label in range(10):
                selected=0
                for name in rng.permutation(sorted(n for n in names if int(n.split("/")[1])==label)):
                    name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
                    if h in hashes or rc["cropped"]:continue
                    hashes.add(h);z=torch.zeros(12,DIM);d=x.clone();drop=torch.randperm(DIM,generator=g)[:2];d[:,drop]=0.
                    vx={"base":torch.cat((x,z,z)),"delay":torch.cat((z,x,z)),"dropout":torch.cat((d,z,z))}
                    row=dict(index=name,split=split,label=label,sha256=h,events=rc["events"],fold=selected%3,receipts={})
                    streams.append((row,vx));selected+=1
                    if selected==quota:break
                if selected!=quota:raise RuntimeError("insufficient balanced actual inventory")
    # Calibration uses only two train recordings per label; no labels beyond
    # stratified inventory and no holdout data enter firing-matching objective.
    calset=[vx["base"] for row,vx in streams if row["split"]=="Train" and row["fold"]==0]
    target=0;cal_ticks=0
    for v in calset:
        _,r=extract(v,w,"no_spend",seed,.8);target+=r["spikes"];cal_ticks+=r["physical_ticks"]
    scale_receipts={"no_spend":dict(selected=.8,target_spikes=target,grid={".8":target})}
    for arm in ("gln1","gln16"):
        grid={}
        for scale in SCALES:
            n=0
            for v in calset:
                _,r=extract(v,w,arm,seed,scale);n+=r["spikes"];cal_ticks+=r["physical_ticks"]
            grid[scale]=n
        best=min(grid,key=lambda k:(abs(grid[k]-target),k))
        scale_receipts[arm]=dict(selected=best,target_spikes=target,grid=grid)
    for row,vx in streams:
        for arm in STP:
            row["receipts"][arm]={}
            for v in VIEWS:
                feat,receipt=extract(vx[v],w,arm,seed,scale_receipts[arm]["selected"]);row["receipts"][arm][v]=receipt;ticks+=receipt["physical_ticks"];spikes+=receipt["spikes"]
                for m in MODES:data[arm][m][v].append(feat[m])
        inventory.append(row)
    tr=[i for i,r in enumerate(inventory) if r["split"]=="Train"];te=[i for i,r in enumerate(inventory) if r["split"]=="Test"]
    y=torch.nn.functional.one_hot(torch.tensor([r["label"] for r in inventory]),10).float();cal={}
    for arm in STP:
        for m in MODES:
            f={v:torch.stack(data[arm][m][v]) for v in VIEWS}
            # Fixed clean/delay augmentation, calibration labels train only.
            model,receipt=train_readout(f["base"][tr],f["delay"][tr],y[tr],[inventory[i]["fold"] for i in tr],True);cal[f"{arm}:{m}"]=receipt
            for v in VIEWS:
                p=predict_readout(model,f[v][te]).argmax(1)
                for i,k in zip(te,p.tolist(),strict=True):rows.append(dict(seed=seed,index=inventory[i]["index"],label=inventory[i]["label"],view=v,arm=arm,encoding=m,prediction=k,correct=k==inventory[i]["label"]))
    return dict(seed=seed,inventory=inventory,actual_native_pool_ticks=ticks,actual_native_synapse_ticks=ticks,actual_calibration_pool_ticks=cal_ticks,scale_calibration=scale_receipts,actual_native_spikes=spikes,cell_ticks=ticks*64,projection_sha256=data_sha256(w),calibration=cal,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (3079,3083):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["actual_native_pool_ticks"],r["actual_native_spikes"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for arm in STP:
        for m in MODES:
            for v in VIEWS:
                rr=[r for r in rows if (r["arm"],r["encoding"],r["view"])==(arm,m,v)];metrics[f"{arm}:{m}:{v}"]=dict(n=len(rr),correct=sum(r["correct"] for r in rr))
    stats={arm:dict(spikes=sum(r["receipts"][arm][v]["spikes"] for run in runs for r in run["inventory"] for v in VIEWS),mean_resource=sum(r["receipts"][arm][v]["mean_resource"] for run in runs for r in run["inventory"] for v in VIEWS)/(sum(len(run["inventory"]) for run in runs)*len(VIEWS))) for arm in STP}
    s=dict(metrics=metrics,stats=stats,counts={k:sum(r[k] for r in runs) for k in ("actual_native_pool_ticks","actual_native_synapse_ticks","actual_native_spikes","cell_ticks","actual_calibration_pool_ticks")},release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
