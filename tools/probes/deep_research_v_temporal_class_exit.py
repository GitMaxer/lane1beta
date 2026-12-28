#!/usr/bin/env python3
"""Actual native event source classification with causal convergence early exit."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,itertools
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_latent_stats_revision as vis
from tools.probes import deep_research_v_shd_latent_stats_revision as aud
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.native_count_latency_archive import native_count_latency,decode_latency
from ziwago.research.temporal_exit_policy import TemporalExitPolicy,select
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
from ziwago.organism.trainer_handoff import data_sha256
def features(s):
    n=len(s)//2;c0,l0=native_count_latency(s[:n]);c1,l1=native_count_latency(s[n:]);return torch.cat((c0,c1,decode_latency(l0,n),decode_latency(l1,len(s)-n)))
def prediction(s,w):
    z=scores(features(s)[None],w)[0];v,ix=torch.topk(z,2)
    return dict(winner=int(ix[0]),margin=float(v[0]-v[1]))
@torch.no_grad()
def acquire(x,seed,w,models=None,policy=None,certificate=None,certificate_bounds=None):
    dim=x.shape[1];syn=GenesisSynapse(dim,64,USSynapseCfg(density=.1),seed=seed);syn.mask.copy_(w>0);syn._invalidate_mask_cache();syn.w_slow.copy_(2.*w);syn.w_fast.zero_();syn.externally_clocked=True;syn.learning_enabled=False;syn.glutamine_rate=16.
    pool=USNeuronPool(64,USNeuronCfg(stochastic=False));pool.reset_state(1);zero=torch.zeros(1,64);events=[];history=[];bounds=[len(x)*i//4 for i in (1,2,3,4)] if certificate_bounds is None else list(certificate_bounds)
    for i,v in enumerate(x):
        out=pool.step(syn.drive(v[None]),zero,zero,capture_refractory_dwell=True);r=out.refractory_dwell_summary
        if not r["valid"] or r["emitted_supra_count"]!=int(out.s.sum()) or not bool(((out.s==0)|(out.s==1)).all()):raise RuntimeError("actual native event receipt")
        events.append(out.s[0].clone());syn.advance_time(1.,s_pre=v.clamp(0,.35),s_post=out.s,decay_weights=False,plasticity_enabled=False,spend_resource=True)
        if certificate is not None and i+1 in bounds:
            j=bounds.index(i+1);history.append(certificate(torch.stack(events)))
            if j<len(bounds)-1 and history[-1]["certified"]:break
        elif models is not None and i+1 in bounds:
            j=bounds.index(i+1);history.append(prediction(torch.stack(events),models[j]))
            if j<len(bounds)-1 and policy.admit(history):break
    return torch.stack(events),history
def run(path,prior,seed,acoustic,frozen=None):
    g=torch.Generator().manual_seed(seed);dim=(aud if acoustic else vis).DIM;e=torch.eye(dim);w=torch.cat((e,(e+e[torch.randperm(dim,generator=g)])*.5));data={};inv=[];ticks=0
    if acoustic:
        import h5py
        files=(("train",h5py.File(path/"shd_train.h5","r")),("test",h5py.File(path/"shd_test.h5","r")))
    else:files=(("Train",zipfile.ZipFile(path/"Train.zip")),("Test",zipfile.ZipFile(path/"Test.zip")))
    for split,f in files:
        rr=[]
        with f:
            for r in prior["inventory"]:
                if r["split"]!=split or r.get("role")=="excluded_cropped":continue
                idx=r["index"]
                if acoustic:
                    x,total,cropped=aud.event_bins(f["spikes/times"][idx],f["spikes/units"][idx])
                    if cropped or data_sha256(x)!=r["input_sha256"]:raise RuntimeError("actual source drift")
                else:
                    raw=f.read(idx);x,rc=vis.event_bins(raw)
                    if hashlib.sha256(raw).hexdigest()!=r["sha256"] or rc["cropped"]:raise RuntimeError("actual source drift")
                s,_=acquire(x,seed,w);ticks+=len(s)
                if data_sha256(s)!=r["native_raster_sha256"]:raise RuntimeError("native source raster drift")
                inv.append(r);rr.append((idx,r["label"],x,s))
        data[split.lower()]=rr
    tr=data["train"];te=data["test"];labels=torch.tensor([r[1] for r in tr]);nclass=20 if acoustic else 10;y=torch.nn.functional.one_hot(labels,nclass).float()
    val=torch.cat([(labels==i).nonzero().flatten()[:1] for i in labels.unique().tolist()]);training=torch.tensor([i for i in range(len(tr)) if i not in set(val.tolist())])
    bounds=[len(tr[0][3])*i//4 for i in (1,2,3,4)]
    models=[fit(torch.stack([features(r[3][:b]) for r in tr])[training],y[training]) for b in bounds]
    def history(s):return [prediction(s[:b],m) for b,m in zip(bounds,models)]
    validation=[history(tr[i][3]) for i in val.tolist()]
    grid=[]
    for stable,margin,drift in itertools.product((2,3),(0.,.01,.03,.05,.1,.2,.4),(.02,.05,.1,.2,.5,10.)):
        p=TemporalExitPolicy(stable,margin,drift);stops=[select(p,z) for z in validation]
        changes=sum(z[i]["winner"]!=z[-1]["winner"] for z,i in zip(validation,stops));savings=sum(bounds[-1]-bounds[i] for i in stops)
        grid.append((p,changes,savings))
    if frozen is None:
        feasible=[r for r in grid if r[1]==0];policy,changes,savings=max(feasible,key=lambda r:(r[2],r[0].stable,r[0].margin,-r[0].drift))
    else:policy=TemporalExitPolicy(**frozen)
    from dataclasses import asdict
    rows=[];online_ticks=0
    for idx,label,x,s in te:
        h=history(s);stop=select(policy,h);online,obs=acquire(x,seed,w,models,policy);online_ticks+=len(online)
        if len(online)!=bounds[stop] or not torch.equal(online,s[:len(online)]) or obs!=h[:stop+1]:raise RuntimeError("actual online/native prefix parity")
        rows.append(dict(index=idx,label=label,full=h[-1]["winner"],online=obs[-1]["winner"],full_ticks=len(s),online_ticks=len(online),stop=stop,correct=obs[-1]["winner"]==label,full_correct=h[-1]["winner"]==label))
    m=dict(n=len(rows),full_correct=sum(r["full_correct"] for r in rows),online_correct=sum(r["correct"] for r in rows),changed=sum(r["online"]!=r["full"] for r in rows),lost_correct=sum(r["full_correct"] and not r["correct"] for r in rows),new_correct=sum(r["correct"] and not r["full_correct"] for r in rows),early=sum(r["stop"]<3 for r in rows),full_ticks=sum(r["full_ticks"] for r in rows),online_ticks=online_ticks)
    return dict(seed=seed,policy=asdict(policy),validation_source_rows=len(validation),validation_changes=sum(z[select(policy,z)]["winner"]!=z[-1]["winner"] for z in validation),validation_saved_ticks=sum(bounds[-1]-bounds[select(policy,z)] for z in validation),grid_count=len(grid),actual_full_native_ticks=ticks,actual_online_native_ticks=online_ticks,metrics=m,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");a=q.parse_args()
    torch.set_num_threads(1);prior=json.loads(a.matched_inventory.read_text());m=(aud if a.acoustic else vis).manifest(a.assets)
    if m!=prior["asset_hashes"]:raise RuntimeError("manifest drift")
    runs=[];frozen=None
    for r in prior["runs"]:
        out=run(a.assets,r,r["seed"],a.acoustic,frozen);frozen=out["policy"];runs.append(out);print(out["seed"],out["metrics"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"raw.json").write_text(json.dumps(dict(runs=runs,release_permitted=False),indent=2)+"\n")
    s=dict(runs=[{k:v for k,v in r.items() if k!="rows"} for r in runs],release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
