#!/usr/bin/env python3
"""V224 source-tuned actual native visual grouped slow resource modulation."""
from __future__ import annotations
import argparse,json,sys,hashlib,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import DIM,event_bins
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.slow_resource_gate import SlowResourceGate
from tools.probes.deep_research_v_resource_classification_learning import fit,scores
from ziwago.organism.trainer_handoff import data_sha256
GRID=((.9,0.),(.9,.5),(.9,2.),(.98,.5),(.98,2.))
@torch.no_grad()
def extract(seed,x,w,perm,decay,strength,shuffle=False):
    syn=GenesisSynapse(DIM,64,USSynapseCfg(density=.1),seed=seed);syn.mask.copy_(w>0);syn._invalidate_mask_cache();syn.w_slow.copy_(2.*w);syn.w_fast.zero_();syn.externally_clocked=True;syn.learning_enabled=False;syn.glutamine_rate=16.
    pool=USNeuronPool(64,USNeuronCfg(stochastic=False));pool.reset_state(1);zero=torch.zeros(1,64);gate=SlowResourceGate(DIM,4,decay,strength,shuffle);gf=[];features=[];rate=[];count=torch.zeros(64);spikes=0
    mask=syn.mask;ix=mask.to(torch.long).argmax(0);cols=torch.arange(DIM);half=len(x)//2
    for t,v in enumerate(x):
        gain=gate.gain(perm);gf.append(float(gain.std()))
        ampa=syn.drive(v[None])*gain[None];out=pool.step(ampa,zero,zero,capture_refractory_dwell=True);r=out.refractory_dwell_summary
        if not r["valid"] or r["emitted_supra_count"]!=int(out.s.sum()):raise RuntimeError("native comparator mismatch")
        count+=out.s[0];spikes+=int(out.s.sum());syn.advance_time(1.,s_pre=v.clamp(0,.35),s_post=out.s,decay_weights=False,plasticity_enabled=False,spend_resource=True)
        u=syn.u_syn[ix,cols]
        if ((syn.u_syn!=u[None,:])&mask).any():raise RuntimeError("nonfactorable native resource")
        gate.observe(1.-u)  # previous physical tick only influences next drive
        if t in (half-1,len(x)-1):features.append(1.-u.clone());rate.append(count/max(1,half));count.zero_()
    return torch.cat(features+rate),spikes,sum(gf)/len(gf)
@torch.no_grad()
def run(path,ex,hashes,seed):
    rng=np.random.default_rng(seed);g=torch.Generator().manual_seed(seed);e=torch.eye(DIM);perm=torch.randperm(DIM,generator=g);w=torch.cat((e,(e+e[perm])*.5));data={};inv=[];ticks=spikes=0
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
                    inv.append(dict(index=n,split=split,role=role,label=label,sha256=h,events=rc["events"],input_sha256=data_sha256(x)));data[role].append((n,label,x));selected+=1
                    if selected==quota:break
                if selected!=quota:raise RuntimeError("insufficient recordings")
    def collect(rr,decay,strength,shuffle=False):
        nonlocal ticks,spikes
        x=[];y=[];ss=[];gg=[]
        for i,label,v in rr:
            a,s,b=extract(seed,v,w,perm,decay,strength,shuffle);ticks+=len(v);spikes+=s;x.append(a);y.append(label);ss.append(s);gg.append(b)
        return torch.stack(x),torch.nn.functional.one_hot(torch.tensor(y),10).float(),ss,gg
    grid=[];best=None
    for decay,strength in GRID:
        x,y,ss,gf=collect(data["fit"],decay,strength);v,vy,vs,vg=collect(data["validation"],decay,strength)
        fitw=fit(x[:,2*DIM:],y);p=scores(v[:,2*DIM:],fitw);correct=int((p.argmax(1)==vy.argmax(1)).sum());mse=float((p-vy).square().mean())
        grid.append(dict(decay=decay,strength=strength,validation_correct=correct,mse=mse,fit_spikes=sum(ss),validation_spikes=sum(vs)))
        k=(correct,-mse,-strength,-decay)
        if best is None or k>best[0]:best=(k,decay,strength)
    rows=[];stats={}
    for arm,decay,strength,sh in (("fixed",.9,0.,False),("selected",best[1],best[2],False),("shuffled",best[1],best[2],True)):
        x,y,ss,gf=collect(data["fit"]+data["validation"],decay,strength,sh);tx,ty,ts,tg=collect(data["test"],decay,strength,sh);stats[arm]=dict(test_spikes=sum(ts),mean_gain_std=sum(tg)/len(tg),decay=decay,strength=strength)
        for mode,sl in (("combined",slice(None)),("resource",slice(0,2*DIM)),("rate",slice(2*DIM,None))):
            p=scores(tx[:,sl],fit(x[:,sl],y))
            for (i,label,_),v in zip(data["test"],p,strict=True):rows.append(dict(seed=seed,index=i,label=label,arm=arm,encoding=mode,prediction=int(v.argmax()),correct=int(v.argmax())==label))
    return dict(seed=seed,inventory=inv,actual_native_ticks=ticks,actual_native_spikes=spikes,grid=grid,stats=stats,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    for seed in (3739,3761):
        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["stats"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for arm in ("fixed","selected","shuffled"):
        for mode in ("combined","resource","rate"):
            v=[r for r in rows if (r["arm"],r["encoding"])==(arm,mode)];metrics[f"{arm}:{mode}"]=dict(n=len(v),correct=sum(r["correct"] for r in v))
    s=dict(metrics=metrics,stats=[r["stats"] for r in runs],actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),actual_native_spikes=sum(r["actual_native_spikes"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
